import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# 1. Load the "Brain"
model = joblib.load("nest_model.pkl")

def simulate_day_with_ai(target_temp=72.0, tolerance=2.0):
    # Setup a new 24-hour test day
    minutes = 24 * 60
    outside_temps = 75 + 20 * np.sin(2 * np.pi * (np.arange(minutes) - 10*60) / (24*60))
    
    current_temp = 72.0
    inside_temps = []
    hvac_actions = []
    
    print("🤖 AI Controller is now managing the home...")

    for m in range(minutes):
        hour = m // 60
        
        # --- THE AI DECISION ---
        # Feature vector for the model: [outside, inside, current_hvac, hour]
        # We assume HVAC is currently OFF (0) to see if we NEED to turn it on
        features = pd.DataFrame([[outside_temps[m], current_temp, 0, hour]], 
                                columns=['outside_temp', 'inside_temp', 'hvac_status', 'hour'])
        
        # AI predicts what the temp will be in 30 minutes
        predicted_future_temp = model.predict(features)[0]
        
        # If the AI predicts we will over-shoot the comfort limit, turn on AC
        if predicted_future_temp > (target_temp + tolerance):
            hvac_on = 1
        else:
            hvac_on = 0
            
        # --- PHYSICS SIMULATION ---
        heat_gain = (outside_temps[m] - current_temp) * 0.002
        cooling = -0.06 if hvac_on == 1 else 0
        current_temp += heat_gain + cooling + np.random.normal(0, 0.005)
        
        inside_temps.append(current_temp)
        hvac_actions.append(hvac_on)

    return outside_temps, inside_temps, hvac_actions

# 2. RUN AND VISUALIZE
outside, inside, actions = simulate_day_with_ai()

plt.figure(figsize=(12, 6))
plt.plot(outside, label='Outside Temp (Weather)', color='orange', linestyle='--')
plt.plot(inside, label='Inside Temp (AI Managed)', color='blue', linewidth=2)
plt.axhline(y=74, color='red', linestyle=':', label='Comfort Limit')
plt.fill_between(range(len(actions)), 60, 65, where=np.array(actions)==1, 
                 color='cyan', alpha=0.3, label='HVAC Active')

plt.title("Nest-Sense: AI Predictive Climate Control")
plt.xlabel("Minutes of the Day")
plt.ylabel("Temperature (°F)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"📊 Total HVAC Runtime: {sum(actions)} minutes today.")