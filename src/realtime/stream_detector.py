import pandas as pd
import pickle
from ..models.anomaly_detector import AnomalyDetector
from ..preprocessing.clean_data import clean_data
from ..preprocessing.normalize import normalize_data
from ..preprocessing.feature_engineering import create_features

class StreamDetector:
    def __init__(self, model_path: str, scaler_path: str):
        self.model = AnomalyDetector()
        self.model.load(model_path)
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
    
    def process_new_data(self, df_new: pd.DataFrame) -> pd.DataFrame:
        df_clean = clean_data(df_new)
        df_feat = create_features(df_clean)
        df_norm, _ = normalize_data(df_feat, scaler=self.scaler)
        
        metric_cols = [col for col in df_norm.columns if col not in ['Datetime(UTC)', 'datacenter', 'instance']]
        X_new = df_norm[metric_cols]
        
        preds = self.model.predict(X_new)
        df_norm['prediction'] = preds
        return df_norm
