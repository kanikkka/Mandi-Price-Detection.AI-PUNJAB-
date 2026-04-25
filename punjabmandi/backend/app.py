import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

st.title("🌾 Mandi Price Prediction System")

# Load data
df = pd.read_csv("data/raw/mandi_data.csv")

# Convert date
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df = df.dropna()

# Sort
df = df.sort_values('date')

# Feature engineering
df['lag1'] = df['price'].shift(1)
df['lag2'] = df['price'].shift(2)
df['ma3'] = df['price'].rolling(3).mean()

df = df.dropna()

# Train model
X = df[['lag1', 'lag2', 'ma3']]
y = df['price']

model = RandomForestRegressor(n_estimators=100)
model.fit(X, y)

# UI Input
st.subheader("Enter Recent Prices")

lag1 = st.number_input("Yesterday Price", value=2000)
lag2 = st.number_input("2 Days Ago Price", value=1950)
ma3 = st.number_input("3 Day Average", value=1980)

# Prediction
if st.button("Predict Price"):
    prediction = model.predict([[lag1, lag2, ma3]])
    st.success(f"Predicted Price: ₹{prediction[0]:.2f}")

# Show data
st.subheader("Data Preview")
st.write(df.tail())