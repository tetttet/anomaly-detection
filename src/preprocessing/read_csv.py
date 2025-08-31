import os
import pandas as pd

def read_metric_csv(folder_path: str) -> pd.DataFrame:
    all_files = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.csv')])
    df_list = []
    metric_name = os.path.basename(folder_path).split('_files')[0]

    for file in all_files:
        df = pd.read_csv(file, sep=';')
        required_cols = ['Datetime(UTC)', 'value', 'datacenter', 'instance']
        if not all(col in df.columns for col in required_cols):
            continue
        
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        
        df['metric'] = metric_name
        
        df_list.append(df)
    
    if df_list:
        df_all = pd.concat(df_list, axis=0, ignore_index=True)
        return df_all
    else:
        return pd.DataFrame()