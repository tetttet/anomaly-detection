import pandas as pd
from sklearn.preprocessing import StandardScaler
from preprocessing.read_csv import read_metric_csv
from preprocessing.read_json import read_metric_json
from preprocessing.clean_data import clean_data
from preprocessing.normalize import normalize_data
from preprocessing.feature_engineering import create_features
from anomaly_detector import AnomalyDetector
import pickle
import os

def train_and_save_model(csv_dirs: dict, json_dirs: dict, save_path: str):
    # Чтение CSV
    df_list = []
    for metric, path in csv_dirs.items():
        df_list.append(read_metric_csv(path))
    
    # Чтение JSON
    for metric, path in json_dirs.items():
        df_list.append(read_metric_json(path))
    
    df = pd.concat(df_list, axis=0, ignore_index=True)
    
    # Очистка
    df = clean_data(df)
    
    # Фичи
    df = create_features(df)
    
    # Нормализация
    df, scaler = normalize_data(df)
    
    # Подготовка X
    metric_cols = [col for col in df.columns if col not in ['Datetime(UTC)', 'datacenter', 'instance']]
    X = df[metric_cols]
    
    # Обучение модели
    model = AnomalyDetector()
    model.fit(X)
    
    # Сохранение модели и scaler
    model.save(save_path)
    with open(save_path.replace('.pkl', '_scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

if __name__ == "__main__":
    from config import CSV_DIRS, JSON_DIRS, MODEL_PATH
    train_and_save_model(CSV_DIRS, JSON_DIRS, MODEL_PATH)
