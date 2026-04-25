"""
external_data.py
----------------
Weather, NASA Parali Burning, aur Cold Storage data collect karta hai.
Ye sab novel features hain jo existing papers mein nahi hain!
"""

import requests
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Punjab ke major districts ke coordinates
PUNJAB_LOCATIONS = {
    "Ludhiana":  {"lat": 30.9010, "lon": 75.8573},
    "Khanna":    {"lat": 30.7046, "lon": 76.2179},
    "Amritsar":  {"lat": 31.6340, "lon": 74.8723},
    "Patiala":   {"lat": 30.3398, "lon": 76.3869},
    "Jalandhar": {"lat": 31.3260, "lon": 75.5762},
}


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — WEATHER DATA
# ══════════════════════════════════════════════════════════════════════════════

def fetch_weather_data(city="Ludhiana", days=5):
    """
    OpenWeatherMap API se weather data fetch karta hai.
    API Key: openweathermap.org par FREE account banao
    """
    api_key = os.getenv("OPENWEATHER_API_KEY", "demo_key")

    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {
        "q":     f"{city},IN",
        "appid": api_key,
        "units": "metric",
        "cnt":   days * 8,  # 3-hour intervals
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        records = []
        for item in data.get("list", []):
            records.append({
                "datetime":    item["dt_txt"],
                "city":        city,
                "temp_c":      item["main"]["temp"],
                "humidity":    item["main"]["humidity"],
                "rainfall_mm": item.get("rain", {}).get("3h", 0),
                "wind_speed":  item["wind"]["speed"],
                "description": item["weather"][0]["description"],
            })

        df = pd.DataFrame(records)
        print(f"Weather data fetched for {city}: {len(df)} records")
        return df

    except Exception as e:
        print(f"Weather API error for {city}: {e}")
        print("Using synthetic weather data...")
        return generate_synthetic_weather(city, days * 8)


def generate_synthetic_weather(city="Ludhiana", records=40):
    """Synthetic weather data — API key nahi hai to ye use karo"""
    np.random.seed(42)
    dates = [datetime.now() + timedelta(hours=3*i) for i in range(records)]
    month = datetime.now().month

    # Punjab ka seasonal temperature
    base_temp = {
        1: 8, 2: 12, 3: 18, 4: 26, 5: 33, 6: 36,
        7: 34, 8: 33, 9: 30, 10: 24, 11: 16, 12: 10
    }.get(month, 25)

    return pd.DataFrame({
        "datetime":    [d.strftime("%Y-%m-%d %H:%M:%S") for d in dates],
        "city":        city,
        "temp_c":      np.random.normal(base_temp, 3, records),
        "humidity":    np.random.uniform(40, 85, records),
        "rainfall_mm": np.random.exponential(0.5, records),
        "wind_speed":  np.random.uniform(2, 15, records),
        "description": np.random.choice(
            ["clear sky", "few clouds", "light rain", "haze"], records),
    })


def fetch_all_weather():
    """Sab mandis ka weather fetch karo"""
    all_weather = []
    for city in PUNJAB_LOCATIONS.keys():
        df = fetch_weather_data(city)
        all_weather.append(df)

    combined = pd.concat(all_weather, ignore_index=True)
    filepath = os.path.join(OUTPUT_DIR, "weather_data.csv")
    combined.to_csv(filepath, index=False)
    print(f"Weather data saved: {filepath}")
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — NASA PARALI BURNING DATA (NOVEL FEATURE!)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_parali_data(days=30):
    """
    NASA FIRMS API se Punjab mein parali (stubble) burning events fetch karta hai.
    
    NOVEL FEATURE: Jab parali jalti hai:
    → Transport ruk jata hai (smoke, road blocks)
    → Mandi mein supply kam hoti hai
    → Price upar jaata hai
    
    FREE API: firms.modaps.eosdis.nasa.gov par register karo
    """
    api_key = os.getenv("NASA_FIRMS_API_KEY", "demo_key")

    # Punjab bounding box
    punjab_bbox = "73.8,29.5,76.9,32.6"  # min_lon,min_lat,max_lon,max_lat

    url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
           f"{api_key}/VIIRS_SNPP_NRT/{punjab_bbox}/{days}")

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        from io import StringIO
        df = pd.read_csv(StringIO(response.text))
        df = df.rename(columns={
            "acq_date": "date",
            "latitude":  "lat",
            "longitude": "lon",
            "brightness": "fire_intensity",
        })
        df["region"] = "Punjab"

        filepath = os.path.join(OUTPUT_DIR, "parali_burning_real.csv")
        df.to_csv(filepath, index=False)
        print(f"NASA Parali data fetched: {len(df)} fire events")
        return df

    except Exception as e:
        print(f"NASA API error: {e}")
        print("Using synthetic parali data...")
        return generate_synthetic_parali(days)


def generate_synthetic_parali(days=365):
    """
    Synthetic parali data — Oct-Nov mein peak hota hai Punjab mein.
    Real pattern follow karta hai.
    """
    np.random.seed(42)
    date_range = pd.date_range(
        start=datetime.now() - timedelta(days=days),
        periods=days, freq="D"
    )

    records = []
    for date in date_range:
        month = date.month
        # Parali burning Oct-Nov mein peak hoti hai Punjab mein
        if month in [10, 11]:
            fire_count = int(np.random.exponential(150))  # High season
        elif month in [4, 5]:
            fire_count = int(np.random.exponential(30))   # Wheat harvest
        else:
            fire_count = int(np.random.exponential(5))    # Off season

        records.append({
            "date":            date.strftime("%Y-%m-%d"),
            "fire_count":      fire_count,
            "fire_intensity":  np.random.uniform(300, 450) if fire_count > 0 else 0,
            "region":          "Punjab",
            "transport_impact": "HIGH" if fire_count > 100
                                else "MEDIUM" if fire_count > 30
                                else "LOW",
        })

    df = pd.DataFrame(records)
    filepath = os.path.join(OUTPUT_DIR, "parali_burning_synthetic.csv")
    df.to_csv(filepath, index=False)
    print(f"Synthetic parali data created: {len(df)} days")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — COLD STORAGE DATA (NOVEL FEATURE!)
# ══════════════════════════════════════════════════════════════════════════════

def generate_cold_storage_data(days=365):
    """
    Punjab ke cold storage occupancy data simulate karta hai.
    
    NOVEL FEATURE: Jab cold storage full hota hai:
    → Farmers forced hote hain maal mandi mein dump karne
    → Supply zyada ho jaati hai
    → Price crash hota hai
    
    Real data: Punjab Mandi Board se contact karo
    """
    np.random.seed(42)
    date_range = pd.date_range(
        start=datetime.now() - timedelta(days=days),
        periods=days, freq="D"
    )

    districts = ["Ludhiana", "Amritsar", "Patiala",
                 "Jalandhar", "Hoshiarpur", "Kapurthala"]

    records = []
    for date in date_range:
        month = date.month
        for district in districts:
            # Aloo storage Oct-Feb mein full hota hai
            if month in [10, 11, 12, 1, 2]:
                occupancy = np.random.uniform(75, 98)
            elif month in [3, 4]:
                occupancy = np.random.uniform(50, 80)
            else:
                occupancy = np.random.uniform(20, 60)

            total_cap = np.random.randint(50000, 200000)

            records.append({
                "date":                date.strftime("%Y-%m-%d"),
                "district":            district,
                "occupancy_pct":       round(occupancy, 1),
                "total_capacity_qtl":  total_cap,
                "used_capacity_qtl":   round(total_cap * occupancy / 100),
                "status": "CRITICAL" if occupancy > 90
                          else "HIGH" if occupancy > 75
                          else "NORMAL",
            })

    df = pd.DataFrame(records)
    filepath = os.path.join(OUTPUT_DIR, "cold_storage_data.csv")
    df.to_csv(filepath, index=False)
    print(f"Cold storage data created: {len(df)} records")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — FESTIVAL + MSP CALENDAR
# ══════════════════════════════════════════════════════════════════════════════

def create_festival_calendar():
    """
    Punjab ke important festivals aur Government MSP announcements.
    Price prediction mein ye important features hain.
    """
    festivals = [
        # 2024
        {"date": "2024-01-14", "event": "Lohri",        "impact": "HIGH",   "type": "festival"},
        {"date": "2024-01-15", "event": "Makar Sankranti","impact": "MEDIUM","type": "festival"},
        {"date": "2024-03-25", "event": "Holi",          "impact": "MEDIUM", "type": "festival"},
        {"date": "2024-04-14", "event": "Baisakhi",      "impact": "HIGH",   "type": "festival"},
        {"date": "2024-10-31", "event": "Diwali",        "impact": "HIGH",   "type": "festival"},
        {"date": "2024-04-01", "event": "MSP Wheat Announced",
                                                          "impact": "HIGH",   "type": "msp"},
        {"date": "2024-07-01", "event": "MSP Rice Announced",
                                                          "impact": "HIGH",   "type": "msp"},
        # 2025
        {"date": "2025-01-13", "event": "Lohri",         "impact": "HIGH",   "type": "festival"},
        {"date": "2025-04-14", "event": "Baisakhi",      "impact": "HIGH",   "type": "festival"},
        {"date": "2025-10-20", "event": "Diwali",        "impact": "HIGH",   "type": "festival"},
        {"date": "2025-04-01", "event": "MSP Wheat Announced",
                                                          "impact": "HIGH",   "type": "msp"},
    ]

    df = pd.DataFrame(festivals)
    df["date"] = pd.to_datetime(df["date"])
    df["days_until"] = (df["date"] - datetime.now()).dt.days

    filepath = os.path.join(OUTPUT_DIR, "festival_calendar.csv")
    df.to_csv(filepath, index=False)
    print(f"Festival calendar created: {len(df)} events")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  External Data Collection Starting...")
    print("=" * 55)

    print("\n[1/4] Weather Data...")
    fetch_all_weather()

    print("\n[2/4] NASA Parali Burning Data...")
    fetch_parali_data(days=30)

    print("\n[3/4] Cold Storage Data...")
    generate_cold_storage_data(days=365)

    print("\n[4/4] Festival Calendar...")
    create_festival_calendar()

    print("\nSab external data collect ho gaya!")
