"""
agmarknet_scraper.py
--------------------
Agmarknet.gov.in se Punjab mandi prices scrape karta hai.
Crops: Gehun, Chawal, Aloo, Pyaaz
Mandis: Ludhiana, Khanna, Amritsar, Patiala, Jalandhar
"""

import requests
import pandas as pd
import time
import os
from datetime import datetime, timedelta

# ── Config ────────────────────────────────────────────────────────────────────
MANDIS = ["Ludhiana", "Khanna", "Amritsar", "Patiala", "Jalandhar"]

CROPS = {
    "Wheat":  "Gehun",
    "Rice":   "Chawal",
    "Potato": "Aloo",
    "Onion":  "Pyaaz",
}

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Agmarknet API ─────────────────────────────────────────────────────────────
def fetch_mandi_prices(state="Punjab", commodity="Wheat",
                       from_date=None, to_date=None):
    """
    Agmarknet Data API se prices fetch karta hai.
    Returns: pandas DataFrame
    """
    if from_date is None:
        from_date = (datetime.now() - timedelta(days=365)).strftime("%d/%m/%Y")
    if to_date is None:
        to_date = datetime.now().strftime("%d/%m/%Y")

    url = "https://agmarknet.gov.in/SearchCmmMkt.aspx"

    params = {
        "Tx_Commodity": commodity,
        "Tx_State":     state,
        "Tx_District":  "0",
        "Tx_Market":    "0",
        "DateFrom":     from_date,
        "DateTo":       to_date,
        "Fr_Date":      from_date,
        "To_Date":      to_date,
        "Tx_Trend":     "0",
        "Tx_CommodityHead": commodity,
        "Tx_StateHead": state,
    }

    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36"),
        "Accept": "text/html,application/xhtml+xml",
    }

    try:
        print(f"  Fetching {commodity} prices for {state}...")
        response = requests.get(url, params=params,
                                headers=headers, timeout=30)
        response.raise_for_status()

        # Tables parse karo HTML se
        tables = pd.read_html(response.text)
        if tables:
            df = tables[0]
            df.columns = df.columns.str.strip()
            print(f"  Got {len(df)} rows for {commodity}")
            return df
        else:
            print(f"  No data found for {commodity}")
            return pd.DataFrame()

    except Exception as e:
        print(f"  Error fetching {commodity}: {e}")
        return pd.DataFrame()


# ── Synthetic Data Generator (fallback) ──────────────────────────────────────
def generate_synthetic_data(days=730):
    """
    Jab real data na mile tab realistic synthetic data generate karta hai.
    LSTM training ke liye enough data milta hai.
    """
    import numpy as np

    print("Generating synthetic mandi price data...")
    np.random.seed(42)

    date_range = pd.date_range(
        start=datetime.now() - timedelta(days=days),
        end=datetime.now(),
        freq="D"
    )

    records = []
    for mandi in MANDIS:
        # Har mandi ka alag base price
        base_prices = {
            "Ludhiana":  2100,
            "Khanna":    2080,
            "Amritsar":  2120,
            "Patiala":   2090,
            "Jalandhar": 2110,
        }

        for crop, crop_hindi in CROPS.items():
            base = base_prices[mandi]
            if crop == "Rice":   base = 2200
            if crop == "Potato": base = 800
            if crop == "Onion":  base = 1500

            price = base
            for date in date_range:
                # Seasonal pattern
                month      = date.month
                season_idx = (
                    1.1 if month in [10, 11, 12]   # Rabi season — high demand
                    else 0.9 if month in [4, 5, 6]  # Off season — low demand
                    else 1.0
                )

                # Festival boost
                festival_boost = (
                    1.05 if month == 10  # Diwali season
                    else 1.03 if month == 1  # Lohri
                    else 1.0
                )

                # Random daily movement
                daily_change = np.random.normal(0, 0.008)
                price = price * (1 + daily_change) * season_idx * festival_boost
                price = max(base * 0.7, min(base * 1.4, price))  # Bounds

                records.append({
                    "Date":         date.strftime("%Y-%m-%d"),
                    "Mandi":        mandi,
                    "Crop":         crop,
                    "Crop_Hindi":   crop_hindi,
                    "Min_Price":    round(price * 0.95, 2),
                    "Max_Price":    round(price * 1.05, 2),
                    "Modal_Price":  round(price, 2),
                    "Arrivals_Qtl": round(np.random.uniform(500, 5000), 0),
                    "State":        "Punjab",
                })

    df = pd.DataFrame(records)
    filepath = os.path.join(OUTPUT_DIR, "mandi_prices_synthetic.csv")
    df.to_csv(filepath, index=False)
    print(f"Synthetic data saved: {filepath} ({len(df)} rows)")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────
def collect_all_data():
    """
    Sabse pehle real data try karta hai,
    fail hone par synthetic data use karta hai.
    """
    print("=" * 55)
    print("  PunjabiMandi.AI — Data Collection Starting")
    print("=" * 55)

    all_data = []

    for crop in CROPS.keys():
        df = fetch_mandi_prices(state="Punjab", commodity=crop)
        if not df.empty:
            df["Crop"] = crop
            all_data.append(df)
        time.sleep(2)  # Server ko rest do

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        filepath = os.path.join(OUTPUT_DIR, "mandi_prices_real.csv")
        combined.to_csv(filepath, index=False)
        print(f"\nReal data saved: {filepath}")
        return combined
    else:
        print("\nReal data nahi mila — synthetic data use kar rahe hain...")
        return generate_synthetic_data()


if __name__ == "__main__":
    df = collect_all_data()
    print(f"\nData collection complete! Shape: {df.shape}")
    print(df.head())
