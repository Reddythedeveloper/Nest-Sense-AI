# 🌡️ Nest-Sense: Adaptive Thermal Forecasting

An AI-driven climate control system that uses **XGBoost Time-Series Forecasting** to proactively manage indoor temperatures.

## 🚀 The Innovation
Traditional thermostats are **reactive** (turning on only when a limit is hit). This system is **proactive**—it predicts the indoor temperature 30 minutes into the future based on external weather trends and the house's "Thermal Fingerprint."

## 🧠 Technical Stack
- **Model:** XGBoost Regressor (Gradient Boosting)
- **Features:** Outside Temp, Inside Temp, Hour of Day, HVAC State.
- **Optimization:** Utilized **NVIDIA Blackwell (RTX 5060)** CUDA acceleration for training.
- **Physics:** Modeled using thermal inertia and heat transfer coefficients.

## 📈 Results
The AI controller successfully maintains the target temperature within a ±2°F tolerance while identifying optimal "Pre-cooling" windows to reduce peak energy demand.