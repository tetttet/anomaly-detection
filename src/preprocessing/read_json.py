import os
import json
import pandas as pd

def read_metric_json(folder_path: str) -> pd.DataFrame:
    all_files = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.json')])
    df_list = []

    metric_name = os.path.basename(folder_path).split('_result')[0]

    for file in all_files:
        with open(file, 'r') as f:
            data = json.load(f)
        if data.get('status') != 'success':
            continue

        for item in data['data']['result']:
            datacenter = item['metric']['datacenter']
            instance = item['metric']['instance']
            values = item['values']  # [timestamp, value]
            temp_df = pd.DataFrame(values, columns=['timestamp', 'value'])
            
            temp_df['Datetime(UTC)'] = pd.to_datetime(temp_df['timestamp'], unit='s')
            temp_df['datacenter'] = datacenter
            temp_df['instance'] = instance
            
            temp_df['metric'] = metric_name
            
            df_list.append(temp_df)
            
    if df_list:
        df_all = pd.concat(df_list, axis=0, ignore_index=True)
        if 'timestamp' in df_all.columns:
            df_all = df_all.drop(columns=['timestamp'])
        return df_all
    else:
        return pd.DataFrame()