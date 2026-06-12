import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# 1. Acquire Data (Using the exact bulletproof method from Week 2)
asset1, asset2 = "AAPL", "KO"
print("Downloading data for ML engine...")
data1 = yf.download(asset1, start="2021-01-01", end="2026-01-01")
data2 = yf.download(asset2, start="2021-01-01", end="2026-01-01")

df = pd.DataFrame()
df[asset1] = data1['Close']
df[asset2] = data2['Close']
df = df.dropna()

# 2. Strategy Math
df['Spread'] = df[asset1] - df[asset2]
rolling_mean = df['Spread'].rolling(window=30).mean()
rolling_std = df['Spread'].rolling(window=30).std()
df['Z_Score'] = (df['Spread'] - rolling_mean) / rolling_std

# 3. FEATURE ENGINEERING (Giving clues to the AI)
df['Spread_Vol'] = df['Spread'].rolling(window=10).std()  # Recent volatility
df['Spread_Mom'] = df['Spread'].diff(5)                   # 5-day momentum
df = df.dropna()

# 4. LABEL CREATION (Target: Will the spread converge toward 0 in the next 5 days?)
df['Future_Z'] = df['Z_Score'].shift(-5)
df['Target'] = np.where(df['Future_Z'].abs() < df['Z_Score'].abs(), 1, 0)
df = df.dropna()

# 5. TRAIN/TEST SPLIT (70% Train, 30% Unseen Test Data)
split_idx = int(len(df) * 0.7)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:].copy()

features = ['Z_Score', 'Spread_Vol', 'Spread_Mom']

# 6. TRAIN THE MACHINE LEARNING MODEL
print("Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(train_df[features], train_df['Target'])

# 7. BACKTEST ON UNSEEN TEST DATA (Comparing Baseline vs ML)
# Predict market environment on the test set
test_df['ML_Signal'] = model.predict(test_df[features])

# Generate positions for baseline strategy
position = 0
base_positions = []
for z in test_df['Z_Score']:
    if z > 2: position = -1
    elif z < -2: position = 1
    elif (position == 1 and z >= 0) or (position == -1 and z <= 0): position = 0
    base_positions.append(position)
test_df['Base_Position'] = base_positions

# ML Strategy: Only take the baseline trade if the AI predicts a good environment (ML_Signal == 1)
test_df['ML_Position'] = test_df['Base_Position'] * test_df['ML_Signal']

# Calculate Returns
test_df['Asset1_Return'] = test_df[asset1].pct_change()
test_df['Asset2_Return'] = test_df[asset2].pct_change()
market_return = test_df['Asset1_Return'] - test_df['Asset2_Return']

test_df['Base_Return'] = test_df['Base_Position'].shift(1) * market_return
test_df['ML_Return'] = test_df['ML_Position'].shift(1) * market_return
test_df = test_df.dropna()

# Cumulative growth
test_df['Cum_Base_Return'] = (1 + test_df['Base_Return']).cumprod() - 1
test_df['Cum_ML_Return'] = (1 + test_df['ML_Return']).cumprod() - 1

# Performance Printout
print("\n================ OUT-OF-SAMPLE TEST RESULTS ================")
print(f"Baseline Strategy Total Return: {test_df['Cum_Base_Return'].iloc[-1]*100:.2f}%")
print(f"ML-Optimized Strategy Total Return: {test_df['Cum_ML_Return'].iloc[-1]*100:.2f}%")
print("============================================================")
# 9. Extract and print Feature Importance
importances = model.feature_importances_
print("\n================ AI FEATURE IMPORTANCE ================")
for name, importance in zip(features, importances):
    print(f"{name}: {importance * 100:.2f}%")
print("=======================================================")


# 8. Plot the Comparison
plt.figure(figsize=(12, 6))
plt.plot(test_df.index, test_df['Cum_Base_Return'] * 100, label='Baseline Strategy', color='red', alpha=0.7)
plt.plot(test_df.index, test_df['Cum_ML_Return'] * 100, label='ML-Optimized Strategy', color='green', linewidth=2)
plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
plt.title('Out-of-Sample Performance: Baseline vs ML-Enhanced Pairs Trading', fontsize=14)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Total Return (%)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
