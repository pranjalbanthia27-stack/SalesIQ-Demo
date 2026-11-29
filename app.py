import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import hashlib
from data_handler import load_uploaded_data, sample_template
from ml_engine import train_models, forecast
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

st.set_page_config(page_title='SalesIQ', page_icon='📊', layout='wide')
BASE = Path(__file__).resolve().parent
st.markdown('''<style>
.stApp {background:#0b1120;color:#e2e8f0;}
[data-testid="stSidebar"] {background:#172136;}
[data-testid="stMetric"] {background:#172136;border:1px solid #334155;border-radius:14px;padding:16px;}
[data-testid="stMetricValue"] {color:#c7d2fe;font-size:clamp(18px,2vw,30px);}
.stApp h1,.stApp h2,.stApp h3 {color:#e2e8f0;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv(BASE / 'data/cleaned_sales.csv', parse_dates=['Order Date'])

st.sidebar.header('Dataset Source')
source = st.sidebar.radio('Choose dataset', [
    'Demo dataset', 'Upload your own dataset'
])

if source == 'Demo dataset':
    df = load_data()
    dataset_key = 'demo'
else:
    st.sidebar.download_button(
        'Download CSV template',
        sample_template(),
        'sample_sales.csv',
        'text/csv'
    )

    st.sidebar.caption('Use anonymized business data.')

    upload = st.sidebar.file_uploader(
        'Upload CSV or Excel (20 MB max)',
        type=['csv', 'xlsx']
    )

    fmt = st.sidebar.selectbox('Date format', [
        'YYYY-MM-DD', 'MM/DD/YYYY', 'DD/MM/YYYY',
        'DD-MM-YYYY', 'MM-DD-YYYY', 'Automatic'
    ])

    formats = {
        'YYYY-MM-DD': '%Y-%m-%d',
        'MM/DD/YYYY': '%m/%d/%Y',
        'DD/MM/YYYY': '%d/%m/%Y',
        'DD-MM-YYYY': '%d-%m-%Y',
        'MM-DD-YYYY': '%m-%d-%Y',
        'Automatic': None
    }

    if upload is None:
        st.info('Upload a sales dataset to begin. Forecasting requires at least 36 consecutive months.')
        st.stop()

    dataset_key = hashlib.sha256(upload.getvalue()).hexdigest() + fmt + upload.name

    if (st.session_state.get('upload_key') != dataset_key
            or 'uploaded_df' not in st.session_state):
        st.session_state.pop('uploaded_df', None)
        st.session_state.pop('upload_key', None)

        try:
            st.session_state['uploaded_df'] = load_uploaded_data(
                upload, formats[fmt]
            )
            st.session_state['upload_key'] = dataset_key
        except Exception as exc:
            st.error(f'Unable to read dataset: {exc}')
            st.stop()

    df = st.session_state['uploaded_df']
if st.session_state.get('active_dataset') != dataset_key:
    for c in ['Year','Region','Category']:
        st.session_state.pop('filter_'+c, None)
    st.session_state.pop('bundle', None)
    st.session_state.pop('training_error', None)
    st.session_state['active_dataset'] = dataset_key
if source == 'Demo dataset' or st.sidebar.button('Train and analyze dataset'):
    if 'bundle' not in st.session_state and 'training_error' not in st.session_state:
        try:
            with st.spinner('Training and comparing models...'):
                st.session_state['bundle'] = train_models(df)
        except ValueError as exc:
            st.session_state['training_error'] = str(exc)
bundle = st.session_state.get('bundle')
st.sidebar.caption('Synthetic demonstration data' if source == 'Demo dataset' else 'Uploaded dataset: session only')
COLORS = ['#818cf8','#38bdf8','#2dd4bf','#f59e0b','#f472b6']

def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#172136', plot_bgcolor='#172136', font_color='#e2e8f0', margin=dict(l=30,r=25,t=65,b=35))
    st.plotly_chart(fig, width="stretch")

def money(x):
    return f'${x:,.2f}'

def aggregate(data, column, metric):
    return data.groupby(column, as_index=False)[metric].sum()

st.title('📊 SalesIQ')
st.caption('Retail Intelligence & Predictive Analytics | AI & Data Science')
st.sidebar.header('Dashboard Filters')
options = {c: sorted(df[c].dropna().unique().tolist()) for c in ['Year','Region','Category']}

def reset_filters():
    for c, values in options.items():
        st.session_state['filter_'+c] = values

st.sidebar.button('Reset all filters', on_click=reset_filters)
selected = {c: st.sidebar.multiselect('Select '+c, values, default=values, key='filter_'+c) for c,values in options.items()}
filtered = df[df['Year'].isin(selected['Year']) & df['Region'].isin(selected['Region']) & df['Category'].isin(selected['Category'])].copy()
st.sidebar.caption(f'{len(filtered):,} of {len(df):,} records selected')
st.sidebar.caption('Forecasting and model evaluation use the full dataset. Monetary values are displayed in USD; no currency conversion is performed.')

sales = filtered['Sales'].sum()
profit = filtered['Profit'].sum()
orders = filtered['Order ID'].nunique() if 'Order ID' in filtered.columns else None
customers = filtered['Customer ID'].nunique() if 'Customer ID' in filtered.columns else None
margin = profit/sales*100 if sales else 0
average = sales/orders if orders else None
# Compare consecutive calendar years with the same region/category filters.
yearly = filtered.groupby('Year')['Sales'].sum().sort_index()
growth = yearly.pct_change(fill_method=None)*100
growth = growth.where(yearly.index.to_series().diff().eq(1))
latest_growth = growth.iloc[-1] if len(growth) else np.nan

# Keep the original four tabs and add a fifth.
tab1,tab2,tab3,tab4,tab5 = st.tabs(['Overview','Sales Analysis','AI Forecasting','Model Performance','Business Insights'])

with tab1:
    st.header('Sales Overview')
    a,b,c,d = st.columns(4)
    a.metric('Total Sales',money(sales)); b.metric('Total Profit',money(profit))
    c.metric('Total Orders', f'{orders:,}' if orders is not None else 'N/A')
    d.metric('Total Customers', f'{customers:,}' if customers is not None else 'N/A')
    a,b,c = st.columns(3)
    a.metric('Profit Margin', f'{margin:.2f}%')
    b.metric('Average Order Value', money(average) if average is not None else 'N/A')
    c.metric('Latest YoY Sales Growth',f'{latest_growth:.2f}%' if pd.notna(latest_growth) else 'N/A')
    if filtered.empty:
        st.warning('No records match your filters. Select values or reset all filters.')
    else:
        monthly = filtered.groupby(pd.Grouper(key='Order Date',freq='MS'))['Sales'].sum().reset_index()
        monthly = monthly[monthly['Order Date'].dt.year.isin(selected['Year'])]
        chart(px.line(monthly,x='Order Date',y='Sales',markers=True,title='Monthly Sales Trend',color_discrete_sequence=COLORS))
        a,b = st.columns(2)
        with a:
            chart(px.bar(aggregate(filtered,'Category','Sales'),x='Category',y='Sales',color='Category',title='Category-wise Sales',color_discrete_sequence=COLORS))
        with b:
            chart(px.pie(filtered,names='Region',values='Sales',hole=.4,title='Region-wise Sales',color_discrete_sequence=COLORS))

with tab2:
    st.header('Detailed Sales Analysis')
    if filtered.empty:
        st.warning('Select filters containing sales records.')
    else:
        a,b = st.columns(2)
        with a:
            chart(px.bar(aggregate(filtered,'Year','Sales'),x='Year',y='Sales',title='Yearly Sales',color_discrete_sequence=COLORS))
        with b:
            chart(px.bar(aggregate(filtered,'Category','Profit'),x='Category',y='Profit',color='Category',title='Category-wise Profit',color_discrete_sequence=COLORS))
        products = filtered.groupby('Product Name',as_index=False).agg(Sales=('Sales','sum'),Profit=('Profit','sum'))
        chart(px.bar(products.nlargest(10,'Sales').sort_values('Sales'),x='Sales',y='Product Name',orientation='h',title='Top 10 Products by Sales',color_discrete_sequence=COLORS))
        chart(px.bar(products.nsmallest(10,'Sales').sort_values('Sales'),x='Sales',y='Product Name',orientation='h',title='Bottom 10 Products by Sales',color_discrete_sequence=['#f59e0b']))
        a,b = st.columns(2)
        with a:
            chart(px.bar(products.nlargest(10,'Profit').sort_values('Profit'),x='Profit',y='Product Name',orientation='h',title='Top 10 Products by Profit',color_discrete_sequence=['#2dd4bf']))
        with b:
            losses = products[products['Profit']<0].nsmallest(10,'Profit')
            if losses.empty: st.info('No loss-making products in this selection.')
            else: chart(px.bar(losses,x='Profit',y='Product Name',orientation='h',title='Top 10 Loss-making Products',color_discrete_sequence=['#f472b6']))
        a,b = st.columns(2)
        with a:
            chart(px.bar(aggregate(filtered,'Segment','Sales'),x='Segment',y='Sales',color='Segment',title='Customer Segment Sales',color_discrete_sequence=COLORS))
        with b:
            chart(px.bar(aggregate(filtered,'Segment','Profit'),x='Segment',y='Profit',color='Segment',title='Customer Segment Profit',color_discrete_sequence=COLORS))
        discount = filtered.groupby('Discount',as_index=False).agg(Average_Profit=('Profit','mean'),Records=('Profit','size'))
        chart(px.scatter(discount,x='Discount',y='Average_Profit',size='Records',title='Discount vs Average Profit',color_discrete_sequence=COLORS))
        st.caption('This shows an association, not proof that discounts cause changes in profit.')
        chart(px.bar(growth.dropna().rename('Growth (%)').reset_index(),x='Year',y='Growth (%)',title='Year-over-Year Sales Growth',color_discrete_sequence=COLORS))
    st.subheader('Sales Records')
    report = filtered.drop(columns=['Customer Name','Customer ID','Postal Code','Order ID','Row ID'],errors='ignore')
    st.dataframe(report,width="stretch")
    st.download_button('Download Sales Report',report.to_csv(index=False),'sales_report.csv','text/csv')

result = comparison = experimental = None
with tab3:
    st.header('Future Sales Forecasting')
    if bundle is None:
        st.info(st.session_state.get('training_error', 'Select Train and analyze dataset in the sidebar.'))
    else:
        st.caption('Forecasts use the full selected dataset, independently of filters. Dates follow the last historical month.')
        months = st.selectbox('Select Forecast Period',[3,6,12])
        history = bundle['history']
        result = forecast(bundle, months)
        a,b,c = st.columns(3)
        a.metric('Total Forecasted Sales',money(result['Predicted Sales'].sum()))
        b.metric('Average Monthly Forecast',money(result['Predicted Sales'].mean()))
        peak = result.loc[result['Predicted Sales'].idxmax()]
        c.metric('Peak Forecast Month',peak['Date'].strftime('%b %Y'),money(peak['Predicted Sales']))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history.index,y=history.values,name='Historical Sales',line=dict(color='#818cf8')))
        fig.add_trace(go.Scatter(x=result['Date'],y=result['Predicted Sales'],mode='lines+markers',name='Forecasted Sales',line=dict(dash='dash',color='#2dd4bf')))
        fig.update_layout(title='Future Sales Forecast')
        chart(fig)
        st.dataframe(result,width='stretch')
        st.download_button('Download Forecast',result.to_csv(index=False),'forecast.csv','text/csv')
        st.caption('Point estimates only; no prediction intervals. Negative predictions, if any, indicate model limitations.')

with tab4:
    st.header('Machine Learning Model Evaluation')
    if bundle is None:
        st.info(st.session_state.get('training_error', 'Train the selected dataset to view evaluation.'))
    else:
        comparison, experimental = bundle['comparison'], bundle['metrics']
        m = experimental.iloc[0]
        def period(key):
            start,end = bundle[key]
            return f'{start:%b %Y} – {end:%b %Y}'
        st.write(f"Selected forecasting model: {m['Model']}")
        st.caption(f"Training: {period('training_dates')} | Validation: {period('validation_dates')} | Test: {period('test_dates')}")
        a,b,c,d = st.columns(4)
        a.metric('Test MAE',f"{m['MAE']:,.2f}")
        b.metric('Test RMSE',f"{m['RMSE']:,.2f}")
        c.metric('Test R²',f"{m['R2']:.4f}" if pd.notna(m['R2']) else 'N/A')
        d.metric('Baseline MAE',f"{m['Baseline MAE']:,.2f}")
        st.write(f"Baseline improvement: {m['Improvement']:.2f}%" if pd.notna(m['Improvement']) else 'Baseline improvement: N/A (zero baseline error)')
        chart(px.bar(pd.DataFrame({'Model':[m['Model'],'Seasonal Baseline'],'MAE':[m['MAE'],m['Baseline MAE']]}),x='Model',y='MAE',color='Model',title='Test MAE Comparison'))
        chart(px.line(bundle['evaluation'],x='Date',y=['Actual Sales','Predicted Sales'],markers=True,title='Actual vs Predicted Sales (Test)'))
        st.header('Advanced Model Comparison')
        st.caption('Selection uses validation MAE only. The selected model is retrained on all history for forecasting.')
        st.dataframe(comparison.round(4),width='stretch',hide_index=True)
        for metric in ['MAE','RMSE','R2']:
            chart(px.bar(comparison,x='Model',y=metric,color='Model',title=f'Validation {metric}',color_discrete_sequence=COLORS))
        st.download_button('Download Model Comparison',comparison.to_csv(index=False),'model_comparison.csv','text/csv')
        st.download_button('Download Model Evaluation',experimental.to_csv(index=False),'best_model_metrics.csv','text/csv')
        with st.expander('Understand evaluation metrics'):
            st.write('MAE and RMSE measure prediction error; lower is better. R² measures explained variation, not classification accuracy. Seasonal baseline uses sales from the same month one year earlier.')

with tab5:
    st.header('Automated Business Insights')
    st.caption('Insights are calculated from the selected filters, not generated by a language model.')
    if filtered.empty:
        st.warning('Select filters containing sales records to generate insights.')
    else:
        category = filtered.groupby('Category')['Sales'].sum()
        region = filtered.groupby('Region')['Sales'].sum()
        regional_profit = filtered.groupby('Region')['Profit'].sum()
        product_sales = filtered.groupby('Product Name')['Sales'].sum()
        product_profit = filtered.groupby('Product Name')['Profit'].sum()
        st.success(f'Leading category: {category.idxmax()} — {money(category.max())} in sales.')
        st.success(f'Leading region: {region.idxmax()} — {money(region.max())} in sales.')
        st.info(f'Most profitable region: {regional_profit.idxmax()} — {money(regional_profit.max())} in profit.')
        st.info(f'Best-selling product: {product_sales.idxmax()} — {money(product_sales.max())}.')
        st.info(f'Most profitable product: {product_profit.idxmax()} — {money(product_profit.max())}.')
        st.write(f'Lowest-selling product: {product_sales.idxmin()} — {money(product_sales.min())}.')
        if product_profit.min()<0: st.warning(f'Largest product loss: {product_profit.idxmin()} — {money(product_profit.min())}.')
        st.subheader('Business Recommendations')
        st.write(f'• Review inventory availability and demand for {category.idxmax()}.')
        st.write(f'• Investigate sales opportunities in {region.idxmin()}.')
        if product_profit.min()<0: st.write('• Review pricing, costs and discounts for loss-making products.')
        if pd.notna(latest_growth): st.write(f'• Latest consecutive-year sales growth: {latest_growth:.2f}%. Investigate the drivers before making decisions.')
        st.write('• Compare discount levels and profitability while accounting for product mix and costs.')
        summary = pd.DataFrame({'Metric':['Total Sales','Total Profit','Orders','Customers','Profit Margin (%)','Average Order Value','Latest YoY Growth (%)'],'Value':[sales,profit,orders,customers,margin,average,latest_growth]})
        st.download_button('Download Business Summary',summary.to_csv(index=False),'business_summary.csv','text/csv')


# Combined export (individual download buttons remain unchanged).
if not filtered.empty:
    archive = BytesIO()
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        z.writestr('sales_report.csv', report.to_csv(index=False))
        if result is not None:
            z.writestr('forecast.csv', result.to_csv(index=False))
        z.writestr('business_summary.csv', summary.to_csv(index=False))
        if comparison is not None:
            z.writestr('model_comparison.csv', comparison.to_csv(index=False))
        if experimental is not None:
            z.writestr('best_model_metrics.csv', experimental.to_csv(index=False))
    st.sidebar.download_button('Download All Reports (ZIP)', archive.getvalue(),
                               'SalesIQ_Reports.zip', 'application/zip')
else:
    st.sidebar.caption('Select sales records to download all reports.')

st.divider()
st.caption('SalesIQ | Artificial Intelligence & Data Science Project')
