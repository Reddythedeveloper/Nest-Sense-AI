import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_thermal_dataset(days=30):
    np.random.seed(42)
    rows = []
    start_time = datetime(2025, 1, 1)
    
    current_temp = 72.0
    
    for i in range(days * 24 * 60):  # Every minute for 30 days
        time = start_time + timedelta(minutes=i)
        hour = time.hour
        
        # 1. Simulate Outside Temp (Cold at night, Hot at 3 PM)
        # We use a sine wave + some daily variation
        outside_temp = 70 + 15 * np.sin(2 * np.pi * (hour - 10) / 24) + np.random.normal(0, 0.5)
        
        # 2. HVAC Logic (Simple On/Off for data generation)
        # If it's over 74 inside, AC turns on (HVAC=1)
        hvac_status = 1 if current_temp > 74 else 0
        
        # 3. Thermal Physics
        # Heat gain from outside (Insulation loss)
        heat_gain = (outside_temp - current_temp) * 0.002
        # Cooling effect from HVAC
        cooling = -0.05 if hvac_status == 1 else 0
        
        current_temp += heat_gain + cooling + np.random.normal(0, 0.01)
        
        rows.append({
            'timestamp': time,
            'outside_temp': outside_temp,
            'hvac_status': hvac_status,
            'hour': hour,
            'inside_temp': current_temp
        })
    
    df = pd.DataFrame(rows)
    df.to_csv("thermal_history.csv", index=False)
    print("✅ Created 'thermal_history.csv' with 30 days of data.")

if __name__ == "__main__":
    generate_thermal_dataset()