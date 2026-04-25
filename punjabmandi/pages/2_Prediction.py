import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

st.title("🔮 Price Prediction")

# Load data
df = pd.read_csv("data/raw/mandi_data.csv")

df['date'] = pd.to_datetime(df['date'], dayfirst=True)
df = df.dropna()
df.columns = df.columns.str.strip()
# 👉 Dropdown
mandi = st.selectbox("Select Mandi", df['mandi'].unique())
commodity = st.selectbox("Select Commodity", df['Commodity'].unique())

# 👉 Filter data
df = df[(df['mandi'] == mandi) & (df['commodity'] == commodity)]
df = df.sort_values('date')

# Feature engineering
df['lag1'] = df['price'].shift(1)
df['lag2'] = df['price'].shift(2)
df['ma3'] = df['price'].rolling(3).mean()
df = df.dropna()

# Train model
X = df[['lag1', 'lag2', 'ma3']]
y = df['price']

model = RandomForestRegressor()
model.fit(X, y)

# 👉 Auto fetch latest values
latest = df.iloc[-1]

lag1 = latest['lag1']
lag2 = latest['lag2']
ma3 = latest['ma3']

st.write("📌 Using latest market data automatically")

if st.button("Predict Next Price"):
    pred = model.predict([[lag1, lag2, ma3]])
    st.success(f"Predicted Price: ₹{pred[0]:.2f}")