import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_data(num_samples=1000):
    """
    Generates synthetic user behavior data with normal patterns,
    a period of statistical drift, and some extreme anomalies for fraud simulation.
    """
    np.random.seed(42)
    
    # Generate sequential timestamps
    start_time = datetime.now() - timedelta(minutes=num_samples)
    timestamps = [start_time + timedelta(minutes=i) for i in range(num_samples)]
    
    user_ids = np.random.randint(1000, 1100, size=num_samples)
    activity_types = np.random.choice(['login', 'transaction', 'view'], size=num_samples)
    
    # Normal behavior (e.g., standard transaction values or session duration)
    # Mean of 50, standard deviation of 10
    values = np.random.normal(loc=50, scale=10, size=num_samples)
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'user_id': user_ids,
        'activity_type': activity_types,
        'value': values
    })
    
    # ----------------------------------------------------
    # Inject Statistical Drift (Gradual Shift in Mean)
    # ----------------------------------------------------
    drift_start = int(num_samples * 0.4)
    drift_end = int(num_samples * 0.8)
    
    # Gradually increase values by an additional +30
    drift_increment = np.linspace(0, 30, drift_end - drift_start)
    df.loc[drift_start:drift_end-1, 'value'] += drift_increment
    
    # Sustain the drift after drift end to simulate a new normal
    df.loc[drift_end:, 'value'] += 30
    
    # ----------------------------------------------------
    # Inject Hard Anomalies (Fraud Simulation)
    # ----------------------------------------------------
    num_anomalies = int(num_samples * 0.03) # 3% anomalies
    
    # Choose random indices to be anomalies, ensuring they are scattered
    anomaly_indices = np.random.choice(range(50, num_samples), size=num_anomalies, replace=False)
    
    # Make anomalous values extremely high (z-score > 6 typically)
    df.loc[anomaly_indices, 'value'] = np.random.uniform(150, 250, size=num_anomalies)

    return df

if __name__ == "__main__":
    df = generate_data()
    print(f"Generated dataset with {len(df)} records.")
    print("Sample:")
    print(df.head())
