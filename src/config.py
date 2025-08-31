import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_DIRS = {
    'metric_1': os.path.join(BASE_DIR, '../data/raw/metric_1_files'),
    'metric_2': os.path.join(BASE_DIR, '../data/raw/metric_2_files'),
    'metric_3': os.path.join(BASE_DIR, '../data/raw/metric_3_files'),
}

JSON_DIRS = {
    'metric_1': os.path.join(BASE_DIR, '../data/raw/operator_metric1_result_mapped_renamed'),
    'metric_2': os.path.join(BASE_DIR, '../data/raw/operator_metric2_result_mapped_renamed'),
    'metric_3': os.path.join(BASE_DIR, '../data/raw/operator_metric3_result_mapped_renamed'),
}

MODEL_PATH = os.path.join(BASE_DIR, 'probe_anomaly_models.pkl')

ISOLATION_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_samples': 'auto',
    'contamination': 0.01,
    'random_state': 42
}

STREAM_INTERVAL = 10  # секунд
