import pandas as pd

# Example transport dataset (columns: datetime, stop_id, passengers, weather, holiday)
df = pd.read_csv("Data/transport.csv", parse_dates=["datetime"])

print(df.head())
print(df.info())
# Extract time-based features
df["hour"] = df["datetime"].dt.hour
df["dayofweek"] = df["datetime"].dt.dayofweek

# Handle missing values
df = df.fillna(method="ffill")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Features: hour, dayofweek, weather, holiday
X = df[["hour", "dayofweek", "weather", "holiday"]]
y = df["passengers"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model R² score:", model.score(X_test, y_test))
# Predict demand for 8 AM on Monday, good weather, not holiday
sample = pd.DataFrame({"hour":[8], "dayofweek":[0], "weather":[1], "holiday":[0]})
prediction = model.predict(sample)
print("Predicted passenger demand:", int(prediction[0]))
import streamlit as st
import pandas as pd
import joblib

st.title("🚌 AI-Powered Bus Demand Predictor")

# Load model
model = joblib.load("bus_demand_model.pkl")

hour = st.slider("Hour of Day", 0, 23, 8)
day = st.selectbox("Day of Week", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
weather = st.selectbox("Weather", ["Clear","Rainy","Snowy"])
holiday = st.selectbox("Holiday?", ["No","Yes"])

day_map = {"Mon":0,"Tue":1,"Wed":2,"Thu":3,"Fri":4,"Sat":5,"Sun":6}
weather_map = {"Clear":1,"Rainy":2,"Snowy":3}

sample = pd.DataFrame({
    "hour":[hour],
    "dayofweek":[day_map[day]],
    "weather":[weather_map[weather]],
    "holiday":[0 if holiday=="Yes" else 0]
})

if st.button("Predict Demand"):
    demand = model.predict(sample)[0]
    st.success(f"Predicted passengers: {int(demand)}")
