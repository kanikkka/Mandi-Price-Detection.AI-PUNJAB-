import streamlit as st
import pandas as pd
import plotly.express as px

st.title("📊 Market Dashboard")

df = pd.read_csv("data/raw/mandi_data.csv")
st.write(df.columns)
# 🔥 CLEAN COLUMNS
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

st.write(df.columns)  # debug

# 👉 date fix
df['arrival_date'] = pd.to_datetime(df['arrival_date'], dayfirst=True)

df = df.dropna()

# 👉 dropdowns
mandi = st.selectbox("Select Mandi", df['market'].unique())
commodity = st.selectbox("Select Commodity", df['commodity'].unique())

# 👉 filter
filtered_df = df[(df['market'] == mandi) & (df['commodity'] == commodity)]

# 👉 sort
filtered_df = filtered_df.sort_values('arrival_date')

# 👉 graph
fig = px.line(
    filtered_df,
    x='arrival_date',
    y='modal_price',
    title=f"{mandi} - {commodity} Price Trend"
)

st.plotly_chart(fig)