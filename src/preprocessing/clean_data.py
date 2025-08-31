import pandas as pd
import numpy as np

def clean_data(df: pd.DataFrame, method='median') -> pd.DataFrame:
    df_clean = df.copy()
    metric_cols = [col for col in df_clean.columns if col not in ['Datetime(UTC)', 'datacenter', 'instance']]

    for col in metric_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)

        if df_clean[col].dropna().empty:
            df_clean[col] = 0.0
            continue

        if method == 'median':
            fill_val = df_clean[col].median()
        else:
            fill_val = df_clean[col].mean()
        df_clean[col] = df_clean[col].fillna(fill_val)

        mean = df_clean[col].mean()
        std = df_clean[col].std()
        upper = mean + 3*std
        lower = mean - 3*std
        df_clean[col] = df_clean[col].clip(lower, upper)

    return df_clean