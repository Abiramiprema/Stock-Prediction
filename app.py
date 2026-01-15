# stock_app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor

st.title("📈 Stock Prediction App")

data = pd.read_csv("stock_data.csv")
data['date'] = pd.to_datetime(data['date'])
st.write("### Dataset Sample", data.head())

# Train model
X = data[['open','high','low','volume']]
y = data['close']
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# User input
open_val = st.number_input("Open Price", float(X['open'].min()), float(X['open'].max()), float(X['open'].mean()))
high_val = st.number_input("High Price", float(X['high'].min()), float(X['high'].max()), float(X['high'].mean()))
low_val = st.number_input("Low Price", float(X['low'].min()), float(X['low'].max()), float(X['low'].mean()))
volume_val = st.number_input("Volume", int(X['volume'].min()), int(X['volume'].max()), int(X['volume'].mean()))

if st.button("Predict Closing Price"):
    sample = np.array([[open_val, high_val, low_val, volume_val]])
    pred = model.predict(sample)[0]
    st.write(f"📅 Predicted closing price for tomorrow: {pred:.2f}")

# Plot
y_pred = model.predict(X)
fig, ax = plt.subplots(figsize=(12,5))
ax.plot(data['date'], y, label='Actual Close', marker='o')
ax.plot(data['date'], y_pred, label='Predicted Close', marker='x')
ax.legend()
ax.grid(True)
st.pyplot(fig)
