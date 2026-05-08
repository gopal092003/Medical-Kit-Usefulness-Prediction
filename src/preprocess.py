import pandas as pd


def preprocess(df, is_train=True):
    df = df.copy()
    
    # Clean negative values
    df['Duration'] = df['Duration'].clip(lower=0)
    df['Sales'] = df['Sales'].clip(lower=0)
    
    # Feature Engineering
    df['Commission_Rate'] = df['Commission'] / (df['Sales'] + 1e-5)
    df['Sales_per_Duration'] = df['Sales'] / (df['Duration'] + 1)
    df['Is_Short_Trip'] = (df['Duration'] <= 10).astype(int)
    df['High_Sales'] = (df['Sales'] > 100).astype(int)
    
    # Gender Handling
    df['Gender'] = df['Gender'].fillna(2)  # 2 = Missing
    df['Gender_Missing'] = (df['Gender'] == 2).astype(int)
    
    # Frequency Encoding
    for col in ['Distributor', 'Product', 'Destination']:
        freq = df[col].value_counts()
        df[f'{col}_freq'] = df[col].map(freq)
    
    return df