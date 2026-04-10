import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

class DriftDetector:
    def __init__(self, window_size=50):
        self.window_size = window_size
        self.history = []
        
    def calculate_z_score(self, value, mean, std):
        """Calculates standard Z-score for outlier detection."""
        if std == 0:
            return 0
        return (value - mean) / std

    def kl_divergence(self, p, q):
        """
        Calculates Kullback-Leibler Divergence between two probability distributions.
        Measures how one probability distribution differs from a second, reference probability distribution.
        """
        p = np.asarray(p, dtype=np.float64) + 1e-10  # add epsilon to avoid div by zero
        q = np.asarray(q, dtype=np.float64) + 1e-10
        p = p / np.sum(p)
        q = q / np.sum(q)
        return np.sum(np.where(p != 0, p * np.log(p / q), 0))

    def detect_drift(self, df, feature='value'):
        """
        Slide through the dataset pretending it's streaming, calculating:
        1. Rolling Mean / Std
        2. Z-Scores
        3. Hypothesis Testing (Kolmogorov-Smirnov test p-value)
        4. KL Divergence
        """
        means = []
        stds = []
        z_scores = []
        ks_p_values = []
        kl_divs = []
        
        # Iterating to simulate real-time processing
        for i in range(len(df)):
            current_val = df.loc[i, feature]
            
            # Initialization phase (filling the first window)
            if i < self.window_size:
                self.history.append(current_val)
                means.append(np.mean(self.history))
                stds.append(np.std(self.history))
                z_scores.append(0.0)
                ks_p_values.append(1.0)
                kl_divs.append(0.0)
            else:
                historical_window = self.history[-self.window_size:]
                
                # Descriptive Stats
                mean = np.mean(historical_window)
                std = np.std(historical_window)
                z_score = self.calculate_z_score(current_val, mean, std)
                
                means.append(mean)
                stds.append(std)
                z_scores.append(z_score)
                
                # Recent short window for comparison
                short_window_size = max(10, int(self.window_size * 0.3))
                current_window = self.history[-short_window_size:] + [current_val]
                
                # Kolmogorov-Smirnov Test (Hypothesis Testing)
                # Null Hypothesis: both samples come from the same distribution
                # If p-value < 0.05, we reject the null hypothesis -> Drift Detected!
                stat, p_value = ks_2samp(historical_window, current_window)
                ks_p_values.append(p_value)
                
                # KL Divergence
                hist_hist, bins = np.histogram(historical_window, bins=10, density=True)
                curr_hist, _ = np.histogram(current_window, bins=bins, density=True)
                kl = self.kl_divergence(hist_hist, curr_hist)
                kl_divs.append(kl)
                
                # Update history
                self.history.append(current_val)

        df['rolling_mean'] = means
        df['rolling_std'] = stds
        df['z_score'] = z_scores
        df['ks_p_value'] = ks_p_values
        df['kl_divergence'] = kl_divs
        
        return df
