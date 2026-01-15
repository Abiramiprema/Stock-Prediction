# 📈 Stock Price Prediction Project
# ---------------------------------

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 1️⃣ Load dataset
data = pd.read_csv("stock_data.csv")
data['date'] = pd.to_datetime(data['date'])
data = data.sort_values('date')

print("✅ Dataset loaded successfully!")
print(data.head())

# 2️⃣ Define features and target
X = data[['open', 'high', 'low', 'volume']]
y = data['close']

# 3️⃣ Train/Test split (80% train, 20% test)
train_size = int(len(data) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 4️⃣ Train Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("\n✅ Model trained successfully!")

# 5️⃣ Predict closing prices
y_pred = model.predict(X_test)

# 6️⃣ Evaluate model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\n🎯 Model Evaluation:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# 7️⃣ Plot Actual vs Predicted
plt.figure(figsize=(12,6))
plt.plot(data['date'][train_size:], y_test.values, label='Actual Close', marker='o')
plt.plot(data['date'][train_size:], y_pred, label='Predicted Close', marker='x')
plt.xlabel('Date')
plt.ylabel('Stock Close Price')
plt.title('📊 Stock Price Prediction')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 8️⃣ Optional: Predict next day based on last row
last_row = X.tail(1)
next_day_pred = model.predict(last_row)[0]
print(f"\n📅 Predicted closing price for next day: {next_day_pred:.2f}")
