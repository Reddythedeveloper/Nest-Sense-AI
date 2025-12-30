import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

# 1. Load and Feature Engineering
df = pd.read_csv("thermal_history.csv")

# We want to predict temp 30 minutes into the future
df['target_temp'] = df['inside_temp'].shift(-30)
df = df.dropna()

# Features: Current state and Time
X = df[['outside_temp', 'inside_temp', 'hvac_status', 'hour']]
y = df['target_temp']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 2. Train the Model
print("🧠 Training the Adaptive Thermal Model...")
model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 3. Evaluate
preds = model.predict(X_test)
error = mean_absolute_error(y_test, preds)
print(f"✅ Training Complete. Avg Prediction Error: {error:.4f} °F")

# Save for your "Device"
joblib.dump(model, "nest_model.pkl")