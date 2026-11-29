"""Read and validate retail datasets without writing user data to disk."""
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = ['Order Date', 'Sales', 'Profit', 'Order ID', 'Customer ID',
            'Category', 'Region', 'Product Name', 'Segment', 'Discount']
MAX_ROWS = 200_000
MAX_BYTES = 20 * 1024 * 1024


def load_uploaded_data(uploaded_file, date_format=None):
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_BYTES:
        raise ValueError('File must be 20 MB or smaller.')
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == '.csv':
        try:
            df = pd.read_csv(BytesIO(raw), encoding='utf-8-sig', nrows=MAX_ROWS+1, dtype=str)
        except UnicodeDecodeError:
            df = pd.read_csv(BytesIO(raw), encoding='latin1', nrows=MAX_ROWS+1, dtype=str)
    elif suffix == '.xlsx':
        df = pd.read_excel(BytesIO(raw), engine='openpyxl', nrows=MAX_ROWS+1, dtype=str)
    else:
        raise ValueError('Upload a CSV or XLSX file.')
    return preprocess_data(df, date_format)


def preprocess_data(df, date_format=None):
    df = df.copy()
    if len(df) > MAX_ROWS:
        raise ValueError('Maximum supported rows: 200,000.')
    df.columns = df.columns.astype(str).str.strip()
    if df.columns.duplicated().any():
        raise ValueError('Duplicate column names are not supported.')
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(missing))
    # Keep only fields used by the dashboard; omit unnecessary personal details.
    df = df[REQUIRED + [c for c in ['Ship Date', 'Quantity', 'Sub-Category'] if c in df]].copy()
    if df.empty:
        raise ValueError('The dataset is empty.')
    for c in ['Order Date', 'Ship Date']:
        if c in df:
            df[c] = pd.to_datetime(df[c], format=date_format or 'mixed', errors='coerce')
            if df[c].isna().any():
                raise ValueError(f'{c} contains missing or invalid dates.')
    for c in ['Sales', 'Profit', 'Discount']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        if not np.isfinite(df[c].to_numpy(dtype=float)).all():
            raise ValueError(f'{c} must contain valid numeric values.')
    if (df['Sales'] < 0).any():
        raise ValueError('Sales must be nonnegative; net returns are not supported.')
    if not df['Discount'].between(0, 1).all():
        raise ValueError('Discount must be a decimal between 0 and 1.')
    for c in ['Order ID', 'Customer ID', 'Category', 'Region', 'Product Name', 'Segment']:
        df[c] = df[c].astype('string').str.strip()
        if df[c].isna().any() or df[c].eq('').any():
            raise ValueError(f'{c} contains missing or empty values.')
    # Do not drop identical transactions: they may be legitimate line items.
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Month Name'] = df['Order Date'].dt.month_name()
    df['Day'] = df['Order Date'].dt.day
    if 'Ship Date' in df:
        df['Shipping Days'] = (df['Ship Date'] - df['Order Date']).dt.days
    return df.sort_values('Order Date').reset_index(drop=True)


def sample_template():
    return pd.DataFrame([{
        'Order Date': '2025-01-15', 'Sales': 250, 'Profit': 50,
        'Order ID': 'ORD-001', 'Customer ID': 'CUST-001',
        'Category': 'Technology', 'Region': 'West',
        'Product Name': 'Demo Phone', 'Segment': 'Consumer', 'Discount': 0.1
    }], columns=REQUIRED).to_csv(index=False)


if __name__ == '__main__':
    sample = pd.read_csv(BytesIO(sample_template().encode()))
    clean = preprocess_data(sample, date_format='%Y-%m-%d')
    print('Data handler test passed:', clean.shape)
    print('Required columns validated and date features generated.')
