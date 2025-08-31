import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.preprocessing.read_csv import read_metric_csv
from src.preprocessing.read_json import read_metric_json
from src.preprocessing.clean_data import clean_data
from src.preprocessing.normalize import normalize_data
from src.preprocessing.feature_engineering import create_features
from src.models.anomaly_detector import AnomalyDetector
import pickle
import os
from time import sleep

def print_step(step_num, description):
    print(f"[Step {step_num}] {description}...")

def train_and_save_model(csv_dirs: dict, json_dirs: dict, save_path: str):
    step = 1

    print_step(step, "Чтение CSV файлов")
    df_list = []
    for metric, path in csv_dirs.items():
        print(f"   - Загружаем CSV для метрики '{metric}' из {path}")
        df_list.append(read_metric_csv(path))
        sleep(0.2)  # Небольшая пауза для красоты
    step += 1

    print_step(step, "Чтение JSON файлов")
    for metric, path in json_dirs.items():
        print(f"   - Загружаем JSON для метрики '{metric}' из {path}")
        df_list.append(read_metric_json(path))
        sleep(0.2)
    step += 1

    # Конкатенация
    # print_step(step, "Объединение всех данных в один DataFrame")
    # df = pd.concat(df_list, axis=0, ignore_index=True)
    # print(f"   - Размер итогового DataFrame: {df.shape}")
    # step += 1
    # Конкатенация
    print_step(step, "Объединение всех данных в один DataFrame")
    df = pd.concat(df_list, axis=0, ignore_index=True)
    print(f"   - Размер итогового DataFrame: {df.shape}")
    
    sample_size = 500000  
    if len(df) > sample_size:
        print(f"   - DataFrame слишком большой, сэмплируем до {sample_size} строк.")
        df = df.sample(n=sample_size, random_state=42, replace=False)
    print(f"   - Размер обработанного DataFrame: {df.shape}")
    
    step += 1

    print_step(step, "Очистка данных")
    df = clean_data(df)
    print(f"   - Пропущенные значения обработаны")
    step += 1

    print_step(step, "Создание признаков (features)")
    df = create_features(df)
    print(f"   - Признаки созданы: {df.columns.tolist()}")
    step += 1

    print_step(step, "Нормализация данных")
    df, scaler = normalize_data(df)
    print(f"   - Нормализация завершена")
    step += 1

    print_step(step, "Подготовка матрицы признаков X")
    metric_cols = [col for col in df.columns if col not in ['Datetime(UTC)', 'datacenter', 'instance']]
    X = df[metric_cols]
    print(f"   - Количество признаков: {len(metric_cols)}")
    step += 1

    print_step(step, "Обучение модели аномалий")
    model = AnomalyDetector()
    model.fit(X)
    print(f"   - Модель обучена")
    step += 1

    print_step(step, "Сохранение модели и scaler")
    model.save(save_path)
    with open(save_path.replace('.pkl', '_scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    print(f"   - Модель сохранена в {save_path}")
    print(f"   - Scaler сохранен в {save_path.replace('.pkl', '_scaler.pkl')}")
    print("Все шаги успешно выполнены!")

if __name__ == "__main__":
    from src.config import CSV_DIRS, JSON_DIRS, MODEL_PATH
    train_and_save_model(CSV_DIRS, JSON_DIRS, MODEL_PATH)
