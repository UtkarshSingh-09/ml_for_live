import json
import pandas as pd

# (Paste your is_movement_significant function here)

# --- Test the Anomaly Detector ---
with open('mock_stock_data.json', 'r') as f:
    stock_data = json.load(f)

if is_movement_significant(stock_data, threshold=3.0):
    print("✅ SUCCESS: Anomaly was correctly detected!")
else:
    print("❌ FAILURE: Anomaly was not detected.")
    