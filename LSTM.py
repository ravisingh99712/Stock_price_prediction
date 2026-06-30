import os
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import date, timedelta
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
import ta

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def get_model_path(ticker):
    safe_name = ticker.replace("-", "_").replace(".", "_")
    return os.path.join(MODEL_DIR, f"{safe_name}_lstm.h5")

ASSETS = {
    "Reliance":  {"ticker": "RELIANCE.NS", "type": "STOCK",  "currency": "₹"},
    "TCS":       {"ticker": "TCS.NS",       "type": "STOCK",  "currency": "₹"},
    "Infosys":   {"ticker": "INFY.NS",      "type": "STOCK",  "currency": "₹"},
    "HDFC Bank": {"ticker": "HDFCBANK.NS",  "type": "STOCK",  "currency": "₹"},
    "Wipro":     {"ticker": "WIPRO.NS",     "type": "STOCK",  "currency": "₹"},
    "Apple":     {"ticker": "AAPL",         "type": "STOCK",  "currency": "$"},
    "Tesla":     {"ticker": "TSLA",         "type": "STOCK",  "currency": "$"},
    "Google":    {"ticker": "GOOGL",        "type": "STOCK",  "currency": "$"},
    "Microsoft": {"ticker": "MSFT",         "type": "STOCK",  "currency": "$"},
    "Amazon":    {"ticker": "AMZN",         "type": "STOCK",  "currency": "$"},
    "Bitcoin":   {"ticker": "BTC-USD",      "type": "CRYPTO", "currency": "$"},
    "Ethereum":  {"ticker": "ETH-USD",      "type": "CRYPTO", "currency": "$"},
    "Solana":    {"ticker": "SOL-USD",      "type": "CRYPTO", "currency": "$"},
    "BNB":       {"ticker": "BNB-USD",      "type": "CRYPTO", "currency": "$"},
}

TIMEFRAMES = {
    "1 Month":  "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year":   "1y",
    "3 Years":  "3y",
    "5 Years":  "5y",
    "All":      "max",
}

START = "2015-01-01"
TODAY = date.today().strftime("%Y-%m-%d")


def to_float(val):
    """Safely convert any value (Series, ndarray, scalar) to Python float."""
    if isinstance(val, pd.Series):
        val = val.iloc[0]
    if isinstance(val, np.ndarray):
        val = val.flat[0]
    return float(val)


def load_data(ticker):
    df = yf.download(ticker, start=START, end=TODAY, auto_adjust=True)
    df.reset_index(inplace=True)
    df.dropna(inplace=True)
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    return df


def load_data_timeframe(ticker, period="1mo"):
    df = yf.download(ticker, period=period, auto_adjust=True)
    df.reset_index(inplace=True)
    df.dropna(inplace=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    return df


def get_stock_info(ticker, currency="$"):
    try:
        stock = yf.Ticker(ticker)
        info  = stock.info
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
        return {
            "name":       info.get("longName", ticker),
            "current":    round(float(price), 2) if price else "N/A",
            "high_52":    info.get("fiftyTwoWeekHigh", "N/A"),
            "low_52":     info.get("fiftyTwoWeekLow",  "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "sector":     info.get("sector", "Crypto" if "USD" in ticker else "N/A"),
            "currency":   currency,
        }
    except:
        return {"name": ticker, "current": "N/A", "high_52": "N/A",
                "low_52": "N/A", "market_cap": "N/A", "sector": "N/A", "currency": currency}


def add_technical_indicators(df):
    close = pd.Series(df["Close"].values.flatten(), index=df.index)
    
    df["MA50"]  = close.rolling(50).mean()
    df["MA100"] = close.rolling(100).mean()
    df["MA200"] = close.rolling(200).mean()
    df["RSI"]   = ta.momentum.RSIIndicator(close=close, window=14).rsi()

    macd = ta.trend.MACD(close=close)
    df["MACD"]        = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()

    bb = ta.volatility.BollingerBands(close=close, window=20)
    df["BB_High"] = bb.bollinger_hband()
    df["BB_Low"]  = bb.bollinger_lband()
    df["BB_Mid"]  = bb.bollinger_mavg()

    return df


def get_ai_signal(df, predicted_price):
    last_close     = to_float(df["Close"].iloc[-1])
    rsi            = to_float(df["RSI"].dropna().iloc[-1])
    predicted_price = to_float(predicted_price)
    change_pct     = ((predicted_price - last_close) / last_close) * 100

    if change_pct > 1 and rsi < 65:
        return "BUY",  "#00c853", change_pct
    elif change_pct < -1 or rsi > 70:
        return "SELL", "#ff1744", change_pct
    else:
        return "HOLD", "#ffd600", change_pct


def train_and_predict(df, ticker=None, sequence_length=100, force_retrain=False):
    close_prices = df["Close"].values.flatten().reshape(-1, 1)
    split        = int(len(close_prices) * 0.70)
    train_data   = close_prices[:split]
    test_data    = close_prices[split:]

    scaler       = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_data)

    x_train, y_train = [], []
    for i in range(sequence_length, len(train_scaled)):
        x_train.append(train_scaled[i - sequence_length:i])
        y_train.append(train_scaled[i, 0])
    x_train, y_train = np.array(x_train), np.array(y_train)

    model_path = get_model_path(ticker) if ticker else None

    # Load existing model if available
    if model_path and os.path.exists(model_path) and not force_retrain:
        model = load_model(model_path)
    else:
        model = Sequential([
            LSTM(50,  activation="relu", return_sequences=True, input_shape=(x_train.shape[1], 1)),
            Dropout(0.2),
            LSTM(60,  activation="relu", return_sequences=True),
            Dropout(0.3),
            LSTM(80,  activation="relu", return_sequences=True),
            Dropout(0.4),
            LSTM(120, activation="relu"),
            Dropout(0.5),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mean_squared_error", metrics=["MAE"])
        model.fit(x_train, y_train, epochs=25, batch_size=32, verbose=0)

        if model_path:
            model.save(model_path)

    past_100    = train_data[-sequence_length:]
    combined    = np.concatenate([past_100, test_data])
    combined_sc = scaler.transform(combined)

    x_test, y_test = [], []
    for i in range(sequence_length, len(combined_sc)):
        x_test.append(combined_sc[i - sequence_length:i])
        y_test.append(combined_sc[i, 0])
    x_test, y_test = np.array(x_test), np.array(y_test)

    y_pred = model.predict(x_test)
    scale  = 1 / scaler.scale_[0]
    y_pred = (y_pred * scale).flatten()
    y_test = (y_test * scale).flatten()

    return y_test, y_pred, model, scaler


def predict_future(model, df, scaler, days=30, sequence_length=100):
    close_prices = df["Close"].values.flatten().reshape(-1, 1)
    last_seq     = scaler.transform(close_prices[-sequence_length:])
    predictions  = []
    current_seq  = last_seq.copy()

    for _ in range(days):
        x    = current_seq.reshape(1, sequence_length, 1)
        pred = model.predict(x, verbose=0)
        predictions.append(float(pred[0, 0]))
        current_seq = np.append(current_seq[1:], pred, axis=0)

    scale        = 1 / scaler.scale_[0]
    predictions  = np.array(predictions) * scale
    last_date    = pd.to_datetime(df["Date"].iloc[-1])
    future_dates = [last_date + timedelta(days=i + 1) for i in range(days)]

    return future_dates, predictions