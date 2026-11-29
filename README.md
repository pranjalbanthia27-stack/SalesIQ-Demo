# SalesIQ – AI-Powered Retail Intelligence

SalesIQ is an interactive retail analytics and machine learning platform that transforms historical sales data into actionable business insights and future sales forecasts.
## Live Application

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://salesiq-demo.streamlit.app)

**Try SalesIQ:** https://salesiq-demo.streamlit.app

Explore the interactive dashboard using the demo dataset
or upload your own CSV/Excel dataset for personalized
sales analytics, machine learning forecasts, and
automated business insights.

## Key Features

- Interactive sales dashboard with KPI metrics
- Custom CSV and Excel dataset uploads
- Automated data validation and preprocessing
- Dynamic machine learning model training
- Automatic model selection using validation MAE
- Sales forecasting for 3, 6 and 12 months
- Interactive visualizations and dashboard filters
- Automated business insights
- Downloadable CSV and ZIP reports

## Machine Learning Models

- Linear Regression
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Models are compared using chronological validation and evaluated on separate test data.

## Technology Stack

Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib, Seaborn, Joblib and OpenPyXL.

## Demo Dataset Performance

| Metric | Result |
|---|---:|
| Total records | 10,000 |
| Selected model | Linear Regression |
| MAE | 7,818.91 |
| RMSE | 9,843.10 |
| R² | 0.4068 |
| Baseline MAE improvement | 30.07% |

These results are based on synthetic demonstration data. Performance varies with uploaded datasets.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset Requirements

- CSV or XLSX format
- Maximum file size: 20 MB
- Required columns available through the downloadable template
- Minimum 36 consecutive months of historical data for forecasting

## Data Privacy

The bundled demonstration dataset is synthetic. Uploaded datasets are processed within the application session. Users should upload anonymized business data only.

## Future Scope

- Advanced time-series forecasting
- Forecast uncertainty intervals
- Inventory optimization
- Database and API integration
- Real-time sales monitoring

## Project Domain

Artificial Intelligence | Machine Learning | Data Science | Business Analytics