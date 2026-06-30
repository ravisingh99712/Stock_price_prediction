import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from LSTM import (load_data, add_technical_indicators,
                  train_and_predict, predict_future,
                  get_ai_signal, ASSETS)

# ── Config ────────────────────────────────────────────────────
# Change asset name to any from this list:
# Stocks  : "Reliance", "TCS", "Infosys", "HDFC Bank", "Wipro"
#           "Apple", "Tesla", "Google", "Microsoft", "Amazon"
# Crypto  : "Bitcoin", "Ethereum", "Solana", "BNB"

ASSET_NAME  = "Apple"
FUTURE_DAYS = 30

# ── Setup ─────────────────────────────────────────────────────
asset    = ASSETS[ASSET_NAME]
ticker   = asset["ticker"]
currency = asset["currency"]

# ── Load Data ─────────────────────────────────────────────────
print(f"\n📥 Loading data for {ASSET_NAME} ({ticker})...")
df = load_data(ticker)
df = add_technical_indicators(df)
print(f"✅ {len(df)} trading days loaded\n")

# ── Train Model ───────────────────────────────────────────────
print("🤖 Training LSTM model... (this takes 2-4 minutes)")
y_test, y_pred, model, scaler = train_and_predict(df)
print("✅ Model trained successfully!\n")

# ── Performance ───────────────────────────────────────────────
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"📋 Model Performance:")
print(f"   MAE  : {currency}{mae:.2f}")
print(f"   RMSE : {currency}{rmse:.2f}\n")

# ── AI Signal ─────────────────────────────────────────────────
predicted_next         = float(y_pred.flatten()[-1])
signal, color, change  = get_ai_signal(df, predicted_next)
print(f"🤖 AI Signal       : {signal}")
print(f"📈 Predicted Price : {currency}{predicted_next:.2f}")
print(f"📊 Change          : {change:+.2f}%\n")

# ── Future Predictions ────────────────────────────────────────
print(f"🔮 Predicting next {FUTURE_DAYS} days for {ASSET_NAME}...")
future_dates, future_preds = predict_future(model, df, scaler, days=FUTURE_DAYS)
print(f"\n📅 Future Price Predictions:")
print("-" * 40)
for date, price in zip(future_dates, future_preds):
    print(f"  {date.strftime('%Y-%m-%d')}  →  {currency}{price:.2f}")
print("-" * 40)

# ── Plot ──────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 10))
fig.patch.set_facecolor("#0e1117")
fig.suptitle(f"{ASSET_NAME} — LSTM Stock Price Prediction",
             fontsize=16, fontweight="bold", color="white")

for ax in axes:
    ax.set_facecolor("#1e2130")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.grid(True, alpha=0.2)

# Actual vs Predicted
axes[0].plot(y_test,           label="Actual Price",    color="#4fc3f7", linewidth=1.5)
axes[0].plot(y_pred.flatten(), label="Predicted Price", color="#ff6b6b", linewidth=1.5, linestyle="--")
axes[0].set_title("Actual vs Predicted Price")
axes[0].set_xlabel("Time")
axes[0].set_ylabel(f"Price ({currency})")
axes[0].legend(facecolor="#1e2130", labelcolor="white")

# Future Forecast
axes[1].plot(df["Date"].tail(100), df["Close"].squeeze().tail(100),
             label="Historical", color="#4fc3f7", linewidth=1.5)
axes[1].plot(future_dates, future_preds,
             label="Forecast", color="#f0c040", linewidth=2, linestyle="--")
axes[1].set_title(f"Next {FUTURE_DAYS}-Day Price Forecast")
axes[1].set_xlabel("Date")
axes[1].set_ylabel(f"Price ({currency})")
axes[1].legend(facecolor="#1e2130", labelcolor="white")

plt.tight_layout()
plt.savefig("prediction_result.png", dpi=150, bbox_inches="tight",
            facecolor="#0e1117")
plt.show()
print(f"\n✅ Chart saved as prediction_result.png")