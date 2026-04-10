def classify_risk(row):
    """
    Classifies risk into: 'Normal', 'Suspicious', or 'Fraudulent'
    based on combined statistical insights and ML anomaly flags.
    """
    # ML flag: -1 indicates anomaly
    ml_flagged = (row['ml_anomaly'] == -1)
    
    # Statistical rules
    extreme_z_score = abs(row['z_score']) > 3.0
    moderate_z_score = abs(row['z_score']) > 2.0
    
    # Kolmogorov tests whether recent window differs from historical: <0.05 is significant shift
    high_drift = row['ks_p_value'] < 0.05
    
    # Fraudulent: Both Model and Statistics agree it's highly abnormal
    if ml_flagged and extreme_z_score:
        return 'Fraudulent'
    
    # Suspicious: Either ML flagged it OR there's a strong statistical shift
    elif ml_flagged or moderate_z_score or high_drift:
        return 'Suspicious'
        
    # Normal: Everything looks okay
    else:
        return 'Normal'
