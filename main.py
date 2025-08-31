import pandas as pd
from src.preprocessing.read_csv import read_metric_csv
from src.preprocessing.read_json import read_metric_json
from src.preprocessing.clean_data import clean_data
from src.preprocessing.feature_engineering import create_features
from src.models.anomaly_detector import AnomalyDetector
import pickle
from time import sleep

OUTPUT_CSV = "train_data_predictions.csv"

def create_csv_from_training_data(csv_dirs, json_dirs, model_path):
    step = 1

    df_list = []
    print("Чтение CSV файлов...")
    for metric, path in csv_dirs.items():
        df_list.append(read_metric_csv(path))
        sleep(0.1)
    print("Чтение JSON файлов...")
    for metric, path in json_dirs.items():
        df_list.append(read_metric_json(path))
        sleep(0.1)
    
    print("Объединение данных...")
    df = pd.concat(df_list, axis=0, ignore_index=True)
    print(f"Размер объединённого DataFrame: {df.shape}")

    sample_size = 500000  
    if len(df) > sample_size:
        print(f"   - DataFrame слишком большой, сэмплируем до {sample_size} строк.")
        df = df.sample(n=sample_size, random_state=42, replace=False)
    print(f"   - Размер обработанного DataFrame: {df.shape}")
    
    step += 1
    
    print("Очистка данных...")
    df = clean_data(df)
    
    print("Создание признаков...")
    df = create_features(df)
    
    print("Загрузка модели...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(model_path.replace('.pkl', '_scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    
    metric_cols = [col for col in df.columns if col not in ['Datetime(UTC)', 'datacenter', 'instance']]
    X = df[metric_cols]
    
    X_scaled = scaler.transform(X)
    
    print("Делаем предсказания...")
    df['prediction'] = model.predict(X_scaled)
    
    if 'Team_Name' not in df.columns:
        df['Team_Name'] = 'team_galaxy'
    
    df_to_save = df[["Team_Name","Datetime(UTC)","metric","value","datacenter","instance","prediction"]]
    df_to_save.to_csv(OUTPUT_CSV, index=False)
    print(f"CSV файл создан: {OUTPUT_CSV}")

if __name__ == "__main__":
    from src.config import CSV_DIRS, JSON_DIRS, MODEL_PATH
    create_csv_from_training_data(CSV_DIRS, JSON_DIRS, MODEL_PATH)
