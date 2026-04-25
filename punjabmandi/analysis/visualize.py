import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/raw/mandi_data.csv")

# Convert date column
df['date'] = pd.to_datetime(df['date'])

# Sort by date
df = df.sort_values('date')

# Plot
plt.figure()
plt.plot(df['date'], df['price'])

plt.xlabel("Date")
plt.ylabel("Price")
plt.title("Wheat Price Trend (Punjab)")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()