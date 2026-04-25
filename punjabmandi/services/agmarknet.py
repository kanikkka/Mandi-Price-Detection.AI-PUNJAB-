import requests
import pandas as pd
import os

def fetch_mandi_data():
    API_KEY = "579b464db66ec23bdd000001fb28130d724a48864ba2e726cdd22d66"

    url = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"

    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": 1000
    }

    response = requests.get(url, params=params)
    data = response.json()

    records = data['records']

    df = pd.DataFrame(records)

    # Filter Punjab + Wheat
    #df = df[df['state'] == 'Punjab']
    #df = df[df['commodity'] == 'Wheat']

    # Select important columns
    df = df[['arrival_date', 'market', 'modal_price']]

    # Rename
    df.columns = ['date', 'mandi', 'price']

    # Save file
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/mandi_data.csv", index=False)

    print("✅ Data saved successfully!")

if __name__ == "__main__":
    fetch_mandi_data()
    print("Total records from API:", len(df))
print(df.head())