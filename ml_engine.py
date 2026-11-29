import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone

FEATURES = ['Time', 'Sin', 'Cos']

def features(dates, start=0):
    dates = pd.DatetimeIndex(dates)
    return pd.DataFrame({'Time': np.arange(start, start+len(dates)),
                         'Sin': np.sin(2*np.pi*dates.month/12),
                         'Cos': np.cos(2*np.pi*dates.month/12)})

def evaluate(y, p):
    return {'MAE': mean_absolute_error(y,p), 'RMSE': np.sqrt(mean_squared_error(y,p)),
            'R2': r2_score(y,p) if len(y)>1 and np.ptp(y)>0 else np.nan}

def train_models(df):
    history = df.resample('MS', on='Order Date')['Sales'].sum()
    n = len(history)
    if n < 36:
        raise ValueError('At least 36 months of sales history are required for model comparison.')
    if df['Order Date'].dt.to_period('M').nunique() != n:
        raise ValueError('Missing calendar months: provide complete monthly history before training.')
    X, y = features(history.index), history.to_numpy()
    models = {'Linear Regression': LinearRegression(), 'Ridge Regression': Ridge(alpha=1),
              'Random Forest': RandomForestRegressor(n_estimators=200, random_state=42),
              'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, learning_rate=.05, max_depth=2, random_state=42)}
    rows = []
    for name, model in models.items():
        model.fit(X.iloc[:-24], y[:-24])
        rows.append({'Model': name, **evaluate(y[-24:-12], model.predict(X.iloc[-24:-12]))})
    comparison = pd.DataFrame(rows).sort_values('MAE').reset_index(drop=True)
    name = comparison.iloc[0]['Model']
    model = clone(models[name]).fit(X.iloc[:-12], y[:-12])
    pred = model.predict(X.iloc[-12:])
    baseline = mean_absolute_error(y[-12:], y[-24:-12])
    scores = evaluate(y[-12:], pred)
    metrics = pd.DataFrame([{'Model': name, **scores, 'Baseline MAE': baseline,
                             'Improvement': 100*(1-scores['MAE']/baseline) if baseline else np.nan}])
    evaluation = pd.DataFrame({'Date': history.index[-12:], 'Actual Sales': y[-12:], 'Predicted Sales': pred})
    model.fit(X,y)
    return {'model': model, 'history': history, 'comparison': comparison, 'metrics': metrics,
            'evaluation': evaluation, 'training_dates': (history.index[0], history.index[-25]),
            'validation_dates': (history.index[-24], history.index[-13]), 'test_dates': (history.index[-12], history.index[-1])}

def forecast(bundle, months):
    if months not in (3,6,12):
        raise ValueError('Choose 3, 6 or 12 months.')
    history = bundle['history']
    dates = pd.date_range(history.index[-1]+pd.offsets.MonthBegin(1), periods=months, freq='MS')
    return pd.DataFrame({'Date': dates, 'Predicted Sales': bundle['model'].predict(features(dates,len(history))).round(2)})

if __name__ == '__main__':
    from pathlib import Path
    df = pd.read_csv(Path(__file__).resolve().parent/'data/cleaned_sales.csv', parse_dates=['Order Date'])
    bundle = train_models(df)
    print(bundle['comparison'].round(4).to_string(index=False))
    print('\nSelected model:', bundle['metrics'].iloc[0]['Model'])
    print(forecast(bundle,3).to_string(index=False))
    print('\nDynamic ML engine test passed!')
