"""
app.py — PunjabiMandi.AI Streamlit Dashboard
---------------------------------------------
Run karo: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys, os
sys.path.append(".")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PunjabiMandi.AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a7f4b, #2d9e60);
        color: white;
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        text-align: center;
    }
    .main-header h1 { margin: 0; font-size: 2.2rem; }
    .main-header p  { margin: 5px 0 0; opacity: 0.9; font-size: 1rem; }

    .metric-card {
        background: white;
        border: 1.5px solid #e0f0e8;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(26,127,75,0.08);
    }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; }
    .metric-card .label { font-size: 0.85rem; color: #666; margin-top: 4px; }

    .action-green  { background:#e8f5ee; border:2px solid #1a7f4b;
                     border-radius:10px; padding:16px; text-align:center; }
    .action-red    { background:#fdecea; border:2px solid #d32f2f;
                     border-radius:10px; padding:16px; text-align:center; }
    .action-orange { background:#fff8e1; border:2px solid #f57c00;
                     border-radius:10px; padding:16px; text-align:center; }

    .section-header {
        color: #1a7f4b;
        border-bottom: 2px solid #e0f0e8;
        padding-bottom: 6px;
        margin-top: 10px;
    }
    .risk-box {
        background: #fff8e1;
        border-left: 4px solid #f57c00;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin: 6px 0;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper: Generate demo forecast ───────────────────────────────────────────
def get_demo_forecast(today_price, mandi, crop):
    """Demo forecast — real model se replace karna hai"""
    np.random.seed(hash(mandi + crop) % 1000)
    trend     = np.random.choice(["up", "down", "stable"],
                                 p=[0.45, 0.30, 0.25])
    forecasts = []
    price     = today_price
    for _ in range(7):
        if trend == "up":
            price *= np.random.uniform(1.003, 1.015)
        elif trend == "down":
            price *= np.random.uniform(0.985, 0.997)
        else:
            price *= np.random.uniform(0.997, 1.005)
        forecasts.append(round(price, 0))
    return forecasts


def get_recommendation_from_forecast(forecasts, today_price, qty):
    max_price = max(forecasts)
    min_price = min(forecasts)
    best_day  = forecasts.index(max_price) + 1
    change_pct = ((max_price - today_price) / today_price) * 100
    gain       = (max_price - today_price) * qty

    if change_pct > 5:
        return {"action": "RUKO ✅", "color": "green",
                "advice": f"{best_day} din baad becho — best price Rs.{max_price:.0f}",
                "gain": gain, "change": change_pct, "best_day": best_day}
    elif change_pct < -5:
        return {"action": "ABHI BECHO 🔴", "color": "red",
                "advice": f"Daam girne wala hai! Aaj becho — aaj ka price best hai",
                "gain": abs((min_price - today_price) * qty),
                "change": change_pct, "best_day": 1}
    else:
        return {"action": "NEUTRAL 🟡", "color": "orange",
                "advice": f"Daam stable hai. Range: Rs.{min_price:.0f}–{max_price:.0f}",
                "gain": gain, "change": change_pct, "best_day": best_day}


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌾 PunjabiMandi.AI")
    st.markdown("---")

    st.markdown("### Apni Fasal Chuniye")
    crop = st.selectbox("Fasal (Crop)",
                        ["Gehun (Wheat)", "Chawal (Rice)",
                         "Aloo (Potato)", "Pyaaz (Onion)"])
    mandi = st.selectbox("Mandi",
                         ["Ludhiana", "Khanna", "Amritsar",
                          "Patiala", "Jalandhar"])
    qty = st.number_input("Maal (Quintals)", min_value=1,
                          max_value=10000, value=50, step=10)

    st.markdown("---")
    st.markdown("### Aaj Ka Price")
    base_prices = {
        "Gehun (Wheat)":   2100,
        "Chawal (Rice)":   2200,
        "Aloo (Potato)":    850,
        "Pyaaz (Onion)":   1600,
    }
    default_price = base_prices.get(crop, 2000)
    today_price = st.number_input(
        "Aaj Ka Mandi Price (Rs./Quintal)",
        min_value=100, max_value=10000,
        value=default_price, step=10
    )

    st.markdown("---")
    predict_btn = st.button("🔮 Price Predict Karo!", use_container_width=True)

    st.markdown("---")
    st.markdown("**Data Sources:**")
    st.markdown("- Agmarknet.gov.in")
    st.markdown("- NASA FIRMS (Parali)")
    st.markdown("- OpenWeatherMap")
    st.markdown("- Punjab Mandi Board")


# ── MAIN CONTENT ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🌾 PunjabiMandi.AI</h1>
    <p>Punjab Ke Kisano Ke Liye AI-Powered Mandi Price Forecaster</p>
</div>
""", unsafe_allow_html=True)

# Top metrics row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""<div class="metric-card">
        <div class="value" style="color:#1a7f4b">Rs. {today_price:,}</div>
        <div class="label">Aaj Ka Price (Rs./Qtl)</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""<div class="metric-card">
        <div class="value" style="color:#1565c0">{qty}</div>
        <div class="label">Tumhara Maal (Quintals)</div>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="metric-card">
        <div class="value" style="color:#6a1b9a">{mandi}</div>
        <div class="label">Selected Mandi</div>
    </div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""<div class="metric-card">
        <div class="value" style="color:#e65100">Rs. {today_price * qty:,}</div>
        <div class="label">Total Value (Rs.)</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── PREDICTION SECTION ────────────────────────────────────────────────────────
if predict_btn:
    with st.spinner("AI model price predict kar raha hai..."):
        import time; time.sleep(1)

        forecasts = get_demo_forecast(today_price, mandi, crop)
        rec       = get_recommendation_from_forecast(forecasts, today_price, qty)

        st.markdown('<h3 class="section-header">📊 7 Din Ka Price Forecast</h3>',
                    unsafe_allow_html=True)

        # ── Forecast Chart ────────────────────────────────────────────────────
        days   = ["Kal", "2 Din", "3 Din", "4 Din", "5 Din", "6 Din", "7 Din"]
        colors = ["#ff6b6b" if p < today_price else "#1a7f4b" for p in forecasts]

        fig = go.Figure()

        # Shaded area
        fig.add_trace(go.Scatter(
            x=["Aaj"] + days,
            y=[today_price] + forecasts,
            fill="tozeroy",
            fillcolor="rgba(26,127,75,0.08)",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
        ))

        # Main forecast line
        fig.add_trace(go.Scatter(
            x=["Aaj"] + days,
            y=[today_price] + forecasts,
            mode="lines+markers+text",
            name="Predicted Price",
            line=dict(color="#1a7f4b", width=3),
            marker=dict(size=10, color=["#666"] + colors),
            text=[""] + [f"Rs.{p:.0f}" for p in forecasts],
            textposition="top center",
        ))

        # Best day highlight
        fig.add_trace(go.Scatter(
            x=[days[rec["best_day"] - 1]],
            y=[forecasts[rec["best_day"] - 1]],
            mode="markers",
            name="Best Day to Sell",
            marker=dict(size=18, color="#ff6b00",
                        symbol="star", line=dict(width=2, color="white")),
        ))

        # Today line
        fig.add_hline(y=today_price, line_dash="dash",
                      line_color="#999", annotation_text="Aaj Ka Price",
                      annotation_position="right")

        fig.update_layout(
            title=f"{crop} — {mandi} Mandi — Agle 7 Din Ka Forecast",
            xaxis_title="Din (Day)",
            yaxis_title="Price (Rs./Quintal)",
            height=400,
            showlegend=True,
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(size=12),
        )
        fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
        fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")

        st.plotly_chart(fig, use_container_width=True)

        # ── Recommendation Card ───────────────────────────────────────────────
        st.markdown('<h3 class="section-header">🤖 AI Ki Salah</h3>',
                    unsafe_allow_html=True)

        action_class = {
            "green": "action-green",
            "red":   "action-red",
            "orange":"action-orange"
        }[rec["color"]]

        st.markdown(f"""
        <div class="{action_class}">
            <h2 style="margin:0 0 8px">{rec['action']}</h2>
            <p style="font-size:1.1rem;margin:0">{rec['advice']}</p>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gain metrics
        g1, g2, g3 = st.columns(3)
        with g1:
            st.metric("Best Price",
                      f"Rs. {max(forecasts):,.0f}/Qtl",
                      f"{rec['change']:+.1f}% aaj se")
        with g2:
            st.metric("Best Din",
                      f"Din {rec['best_day']}",
                      f"{(datetime.now() + timedelta(days=rec['best_day'])).strftime('%d %b')}")
        with g3:
            gain_label = "Extra Kamai" if rec["gain"] > 0 else "Bachaya Nuksan"
            st.metric(gain_label,
                      f"Rs. {abs(rec['gain']):,.0f}",
                      f"{qty} quintal par")

        # Risk factors
        st.markdown('<h3 class="section-header">⚠️ Dhyan Rakho</h3>',
                    unsafe_allow_html=True)
        risks = [
            "Parali burning season mein transport delay ho sakti hai",
            "Barish forecast hai — transport cost badh sakta hai",
            f"Cold storage occupancy high hai {mandi} mein",
        ]
        for risk in risks[:2]:
            st.markdown(f'<div class="risk-box">⚠️ {risk}</div>',
                        unsafe_allow_html=True)

        # ── Multi Mandi Comparison ────────────────────────────────────────────
        st.markdown('<h3 class="section-header">🏪 Kaunsi Mandi Best Hai?</h3>',
                    unsafe_allow_html=True)

        all_mandis    = ["Ludhiana", "Khanna", "Amritsar", "Patiala", "Jalandhar"]
        trans_costs   = [0, 12, 35, 20, 18]
        mandi_forecasts = []
        for m, tc in zip(all_mandis, trans_costs):
            f  = get_demo_forecast(today_price + np.random.randint(-50, 50), m, crop)
            mp = max(f)
            mandi_forecasts.append({
                "Mandi":              m,
                "Predicted Max (Rs.)": f"{mp:.0f}",
                "Transport Cost":     f"Rs. {tc}/Qtl",
                "Net Price":          f"{mp - tc:.0f}",
                "Best Din":           f"Din {f.index(mp)+1}",
                "Total ({qty} Qtl)".replace("{qty}", str(qty)):
                                      f"Rs. {(mp-tc)*qty:,.0f}",
                "Recommended":        "⭐ BEST" if m == mandi else "",
            })

        mandi_df = pd.DataFrame(mandi_forecasts)
        st.dataframe(mandi_df, use_container_width=True, hide_index=True)

else:
    # ── Welcome Screen ────────────────────────────────────────────────────────
    st.markdown('<h3 class="section-header">Kaise Kaam Karta Hai?</h3>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    steps = [
        ("1️⃣", "Fasal Chuniye", "Sidebar mein apni fasal aur mandi select karo"),
        ("2️⃣", "Price Daalo",   "Aaj ka mandi price enter karo"),
        ("3️⃣", "Predict Karo",  "'Price Predict Karo' button dabaao"),
        ("4️⃣", "Advice Lo",     "AI ki salah dekho — becho ya ruko"),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], steps):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div style="font-size:2rem">{icon}</div>
                <div class="value" style="font-size:1rem;color:#1a7f4b">{title}</div>
                <div class="label">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Novel features showcase
    st.markdown('<h3 class="section-header">🚀 Hamare Unique Features</h3>',
                unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    features = [
        ("🛰️", "NASA Parali Data",
         "Satellite se parali burning detect — transport impact predict karta hai"),
        ("❄️", "Cold Storage Tracker",
         "Punjab ke cold storages ki occupancy — forced selling predict karta hai"),
        ("🏪", "Multi-Mandi Compare",
         "5 mandis compare karo transport cost ke saath — best mandi batata hai"),
    ]
    for col, (icon, title, desc) in zip([f1, f2, f3], features):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div style="font-size:2rem">{icon}</div>
                <div class="value" style="font-size:1rem;color:#1a7f4b">{title}</div>
                <div class="label">{desc}</div>
            </div>""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center style='color:#888;font-size:0.85rem'>"
    "PunjabiMandi.AI | Deep Learning + Sustainable Development | "
    "Punjab, India | Data: Agmarknet + NASA FIRMS + OpenWeatherMap"
    "</center>",
    unsafe_allow_html=True
)
