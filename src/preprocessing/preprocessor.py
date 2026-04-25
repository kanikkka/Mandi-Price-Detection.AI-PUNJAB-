"""
preprocessor.py
---------------
Raw data ko clean karke model ke liye ready karta hai.
Feature engineering bhi yahan hoti hai.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

RAW_DIR       = "data/raw"
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    """Sab raw data files load karta hai"""
    print("Loading raw data...")

    # Mandi prices
    price_file = os.path.join(RAW_DIR, "mandi_prices_real.csv")
    if not os.path.exists(price_file):
        price_file = os.path.join(RAW_DIR, "mandi_prices_synthetic.csv")
    prices = pd.read_csv(price_file)
    prices["Date"] = pd.to_datetime(prices["Date"])

    # Parali data
    parali_file = os.path.join(RAW_DIR, "parali_burning_real.csv")
    if not os.path.exists(parali_file):
        parali_file = os.path.join(RAW_DIR, "parali_burning_synthetic.csv")
    parali = pd.read_csv(parali_file)
    parali["date"] = pd.to_datetime(parali["date"])

    # Cold storage
    cold = pd.read_csv(os.path.join(RAW_DIR, "cold_storage_data.csv"))
    cold["date"] = pd.to_datetime(cold["date"])

    # Festival calendar
    fest = pd.read_csv(os.path.join(RAW_DIR, "festival_calendar.csv"))
    fest["date"] = pd.to_datetime(fest["date"])

    print(f"Prices: {prices.shape}, Parali: {parali.shape}, "
          f"Cold: {cold.shape}, Festivals: {fest.shape}")
    return prices, parali, cold, fest


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(prices, parali, cold, fest):
    """
    Sab features combine karke ek master dataframe banata hai.
    Ye features LSTM ko feed ki jaengi.
    """
    print("Engineering features...")

    # ── Price features (lag + rolling) ────────────────────────────────────────
    df = prices.sort_values(["Mandi", "Crop", "Date"]).copy()
    df = df.groupby(["Mandi", "Crop"], group_keys=False).apply(_add_price_features)

    # ── Month / Season features ───────────────────────────────────────────────
    df["month"]        = df["Date"].dt.month
    df["day_of_week"]  = df["Date"].dt.dayofweek
    df["day_of_year"]  = df["Date"].dt.dayofyear

    # Season encode karo
    df["season"] = df["month"].map({
        12: 0, 1: 0, 2: 0,   # Winter
        3: 1,  4: 1, 5: 1,   # Spring
        6: 2,  7: 2, 8: 2,   # Summer
        9: 3, 10: 3, 11: 3,  # Autumn (Parali season!)
    })

    # ── Parali burning feature (NOVEL) ─────────────────────────────────────────
    parali_daily = parali.groupby("date")["fire_count"].sum().reset_index()
    parali_daily.columns = ["Date", "parali_fire_count"]
    parali_daily["Date"] = pd.to_datetime(parali_daily["Date"])
    df = df.merge(parali_daily, on="Date", how="left")
    df["parali_fire_count"] = df["parali_fire_count"].fillna(0)
    # High parali = transport impact
    df["parali_high"] = (df["parali_fire_count"] > 100).astype(int)

    # ── Cold storage feature (NOVEL) ──────────────────────────────────────────
    cold_avg = cold.groupby("date")["occupancy_pct"].mean().reset_index()
    cold_avg.columns = ["Date", "cold_storage_pct"]
    cold_avg["Date"] = pd.to_datetime(cold_avg["Date"])
    df = df.merge(cold_avg, on="Date", how="left")
    df["cold_storage_pct"] = df["cold_storage_pct"].fillna(
        df["cold_storage_pct"].mean())
    # Critical storage = forced selling pressure
    df["storage_critical"] = (df["cold_storage_pct"] > 85).astype(int)

    # ── Festival feature ──────────────────────────────────────────────────────
    def days_to_next_festival(date):
        future = fest[fest["date"] >= date]
        if future.empty:
            return 30
        diff = (future["date"].min() - date).days
        return min(diff, 30)

    df["days_to_festival"] = df["Date"].apply(days_to_next_festival)
    df["festival_near"]    = (df["days_to_festival"] <= 7).astype(int)

    # ── MSP feature ───────────────────────────────────────────────────────────
    # Approximate MSP values (update with real govt data)
    msp_values = {
        2022: {"Wheat": 2015, "Rice": 2040, "Potato": 600, "Onion": 1000},
        2023: {"Wheat": 2125, "Rice": 2183, "Potato": 650, "Onion": 1100},
        2024: {"Wheat": 2275, "Rice": 2300, "Potato": 700, "Onion": 1200},
        2025: {"Wheat": 2425, "Rice": 2450, "Potato": 750, "Onion": 1300},
    }
    def get_msp(row):
        year = row["Date"].year
        yr = msp_values.get(year, msp_values[2024])
        return yr.get(row["Crop"], 1000)

    df["msp_price"]  = df.apply(get_msp, axis=1)
    df["price_vs_msp"] = df["Modal_Price"] / df["msp_price"]

    print(f"Features engineered. Final shape: {df.shape}")
    return df.dropna()


def _add_price_features(group):
    """Ek crop-mandi group ke liye price features add karta hai"""
    g = group.copy()
    # Lag features — pichle dino ka price
    for lag in [1, 3, 7, 14, 30]:
        g[f"price_lag_{lag}d"] = g["Modal_Price"].shift(lag)

    # Rolling averages
    for window in [7, 14, 30]:
        g[f"price_ma_{window}d"] = g["Modal_Price"].rolling(window).mean()
        g[f"price_std_{window}d"] = g["Modal_Price"].rolling(window).std()

    # Price momentum
    g["price_momentum_7d"]  = g["Modal_Price"] - g["price_lag_7d"]
    g["price_momentum_14d"] = g["Modal_Price"] - g["price_lag_14d"]

    # Price change %
    g["price_change_pct"] = g["Modal_Price"].pct_change() * 100

    # Arrivals lag
    g["arrivals_lag_1d"] = g["Arrivals_Qtl"].shift(1)
    g["arrivals_ma_7d"]  = g["Arrivals_Qtl"].rolling(7).mean()

    return g


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — NORMALIZATION + SEQUENCE CREATION
# ══════════════════════════════════════════════════════════════════════════════

FEATURES = [
    "Modal_Price", "Arrivals_Qtl",
    "price_lag_1d", "price_lag_3d", "price_lag_7d", "price_lag_14d",
    "price_ma_7d", "price_ma_14d", "price_ma_30d",
    "price_momentum_7d", "price_change_pct",
    "parali_fire_count", "parali_high",        # Novel feature 1
    "cold_storage_pct", "storage_critical",    # Novel feature 2
    "days_to_festival", "festival_near",       # Novel feature 3
    "price_vs_msp",                            # Novel feature 4
    "month", "season", "day_of_week",
]


def create_sequences(df, mandi="Ludhiana", crop="Wheat",
                     lookback=30, forecast=7):
    """
    LSTM ke liye sequences banata hai.
    Input:  pichle 30 din ka data
    Output: agle 7 din ka price
    """
    subset = df[(df["Mandi"] == mandi) & (df["Crop"] == crop)].copy()
    subset = subset.sort_values("Date")

    # Features filter — jo columns hain unhi ko use karo
    available = [f for f in FEATURES if f in subset.columns]
    data       = subset[available].values

    # Normalize
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    # Save scaler
    scaler_path = os.path.join(PROCESSED_DIR,
                               f"scaler_{mandi}_{crop}.pkl")
    joblib.dump(scaler, scaler_path)

    X, y = [], []
    price_idx = available.index("Modal_Price")

    for i in range(len(scaled) - lookback - forecast):
        X.append(scaled[i:i + lookback])
        y.append(scaled[i + lookback:i + lookback + forecast, price_idx])

    X = np.array(X)
    y = np.array(y)

    # Train / Validation / Test split (70/15/15)
    n       = len(X)
    tr_end  = int(n * 0.70)
    val_end = int(n * 0.85)

    splits = {
        "X_train": X[:tr_end],  "y_train": y[:tr_end],
        "X_val":   X[tr_end:val_end], "y_val": y[tr_end:val_end],
        "X_test":  X[val_end:], "y_test": y[val_end:],
        "scaler":  scaler,
        "features": available,
        "dates":    subset["Date"].values[lookback + forecast:],
    }

    print(f"{mandi} - {crop}: Train={splits['X_train'].shape}, "
          f"Val={splits['X_val'].shape}, Test={splits['X_test'].shape}")
    return splits


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_collection.agmarknet_scraper import generate_synthetic_data
    from src.data_collection.external_data import (
        generate_synthetic_parali, generate_cold_storage_data,
        create_festival_calendar
    )

    print("Generating all synthetic data first...")
    generate_synthetic_data()
    generate_synthetic_parali()
    generate_cold_storage_data()
    create_festival_calendar()

    prices, parali, cold, fest = load_data()
    df = engineer_features(prices, parali, cold, fest)

    filepath = os.path.join(PROCESSED_DIR, "master_features.csv")
    df.to_csv(filepath, index=False)
    print(f"\nMaster features saved: {filepath}")

    # Ek example sequence banao
    splits = create_sequences(df, mandi="Ludhiana", crop="Wheat")
    print(f"\nFeatures used: {splits['features']}")
    print("Preprocessing complete!")
