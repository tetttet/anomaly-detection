import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np

def normalize_data(df: pd.DataFrame, scaler: StandardScaler = None):
    df_norm = df.copy()
    metric_cols = [col for col in df_norm.columns if col not in ['Datetime(UTC)', 'datacenter', 'instance']]
    df_norm[metric_cols] = df_norm[metric_cols].replace([np.inf, -np.inf], np.nan)

    for col in metric_cols:
        df_norm[col].fillna(df_norm[col].median(), inplace=True)

    if scaler is None:
        scaler = StandardScaler()
        df_norm[metric_cols] = scaler.fit_transform(df_norm[metric_cols])
    else:
        df_norm[metric_cols] = scaler.transform(df_norm[metric_cols])

    return df_norm, scaler
