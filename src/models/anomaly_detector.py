from sklearn.ensemble import IsolationForest
import pickle

class AnomalyDetector:
    def __init__(self, model=None):
        self.model = model or IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    
    def fit(self, X):
        self.model.fit(X)
    
    def predict(self, X):
        """
        Возвращает 0 = normal, 1 = anomaly
        """
        preds = self.model.predict(X)
        # IsolationForest: 1 = normal, -1 = anomaly
        return [0 if p==1 else 1 for p in preds]
    
    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load(self, path):
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
