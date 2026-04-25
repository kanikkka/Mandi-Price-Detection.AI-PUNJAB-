import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
# Load data
df = pd.read_csv("data/raw/mandi_data.csv")

print("Total rows:", len(df))

# ❌ Empty check
if len(df) == 0:
    print("No data found")
    exit()

# Convert date
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Remove invalid rows
df = df.dropna()

# Sort
df = df.sort_values('date')

# 🔥 Feature Engineering
df['lag1'] = df['price'].shift(1)
df['lag2'] = df['price'].shift(2)
df['ma3'] = df['price'].rolling(3).mean()

# Remove NaN
df = df.dropna()

print("Rows after feature engineering:", len(df))

# ❌ Safety check
if len(df) == 0:
    print("No data after processing")
    exit()

# Features
X = df[['lag1', 'lag2', 'ma3']]
y = df['price']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# 🔥 Model
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

print("Model trained successfully!")
# 🔥 Evaluation
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

# Graph
plt.figure()
plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")

plt.legend()
plt.title("Random Forest Price Prediction")

plt.show()