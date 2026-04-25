import streamlit as st

st.set_page_config(page_title="Mandi AI", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    .title {
        font-size: 50px;
        font-weight: bold;
        color: #00ffcc;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="title">🌾 Smart Mandi AI System</p>', unsafe_allow_html=True)

st.write("AI-powered mandi price prediction system 🚀")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("📊 Market Analysis")

with col2:
    st.success("🔮 Price Prediction")

with col3:
    st.warning("📈 Data Visualization")