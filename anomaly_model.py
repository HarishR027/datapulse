import pandas as pd
from sklearn.ensemble import IsolationForest

class AnomalyModel:
    def __init__(self, contamination=0.03):
        """
        Isolation Forest works well for multidimensional anomaly detection.
        Contamination is the expected proportion of outliers in the data.
        """
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.is_trained = False

    def train(self, df, features):
        """
        Train the model on an initial secure baseline of data (where we assume mostly normal behavior).
        """
        if len(df) > 10:
            self.model.fit(df[features])
            self.is_trained = True
            
    def predict(self, df, features):
        """
        Predict anomalies based on trained baseline.
        Returns prediction array (-1 means anomaly, 1 means normal) and the anomaly scores.
        """
        if not self.is_trained:
            # Fallback if not enough data to train yet
            return [1] * len(df), [0] * len(df)
            
        # 1 = Inlier, -1 = Outlier
        preds = self.model.predict(df[features])
        # Lower score = more abnormal
        scores = self.model.decision_function(df[features])
        
        return preds, scores
