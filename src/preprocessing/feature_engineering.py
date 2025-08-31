import pandas as pd

def create_features(df: pd.DataFrame, lags=[1,2,3]):
    df_feat = df.copy()
    metric_cols = [col for col in df.columns if col not in ['Datetime(UTC)', 'datacenter', 'instance']]

    for col in metric_cols:
        for lag in lags:
            df_feat[f'{col}_lag{lag}'] = df_feat.groupby(['datacenter', 'instance'])[col].shift(lag)
        # Разности
        df_feat[f'{col}_diff'] = df_feat.groupby(['datacenter', 'instance'])[col].diff()
    
    df_feat.fillna(0, inplace=True)
    return df_feat
