# ================================
# AI for Transport System
# Generate dataset + Train model
# ================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# ------------------------
# Step 1: Generate Dataset
# ------------------------
np.random.seed(42)

# 1 month of hourly data
date_rng = pd.date_range(start="2023-01-01", end="2023-01-31 23:00:00", freq="h")

# Features
hours = date_rng.hour
days_of_week = date_rng.dayofweek

# Weather: 1=Clear, 2=Rainy, 3=Snowy
weather = np.random.choice([1, 2, 3], size=len(date_rng), p=[0.7, 0.25, 0.05])

# Holiday (weekend indicator)
holiday = np.where(days_of_week >= 5, 1, 0)

# Passenger demand formula
base_passengers = 20 + (hours * 5)
rush_hour = np.where(((hours >= 7) & (hours <= 9)) | ((hours >= 17) & (hours <= 19)), 100, 0)
weekend_adj = np.where(days_of_week >= 5, -30, 0)
weather_adj = np.where(weather==2, -20, 0) + np.where(weather==3, -40, 0)

passengers = base_passengers + rush_hour + weekend_adj + weather_adj + np.random.randint(-10, 20, size=len(date_rng))
passengers = np.where(passengers < 0, 0, passengers)

# Build dataframe
df = pd.DataFrame({
    "datetime": date_rng,
    "hour": hours,
    "dayofweek": days_of_week,
    "weather": weather,
    "holiday": holiday,
    "passengers": passengers
})

# Save to CSV
df.to_csv("Data/transport.csv", index=False)
print(" transport.csv generated")

# ------------------------
# Step 2: Train Model
# ------------------------
X = df[["hour", "dayofweek", "weather", "holiday"]]
y = df["passengers"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "bus_demand_model.pkl")
print(" bus_demand_model.pkl trained and saved")
