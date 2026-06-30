# 📊 AI Financial Market Prediction System

An AI-powered Financial Market Prediction System built using **Long Short-Term Memory (LSTM) Neural Networks**. This project analyzes historical stock and crypto market data, applies professional technical indicators, and predicts future prices using Deep Learning techniques.

---

## 🚀 Features

- ✅ Historical stock & crypto price analysis
- ✅ Data preprocessing and feature scaling (MinMaxScaler)
- ✅ 4-Layer LSTM Deep Learning model
- ✅ Future price prediction (up to 60 days)
- ✅ Technical Indicators — RSI, MACD, Bollinger Bands, Moving Averages
- ✅ Candlestick Chart with green/red candles
- ✅ Chart Timeframe Selector (1M / 3M / 6M / 1Y / 3Y / 5Y / All)
- ✅ Latest Market Data Table (Close, High, Low, Open, Volume)
- ✅ AI Signal — BUY / SELL / HOLD
- ✅ Prediction % Change
- ✅ Stock Summary Card (Current Price, 52-Week High/Low, Market Cap)
- ✅ Pre-trained Model Caching — instant predictions after first training
- ✅ CSV Download of future predictions
- ✅ Dark Theme Streamlit Web Application
- ✅ Supports US Stocks, Indian Stocks (NSE) & Cryptocurrency

---

## 🛠️ Tech Stack

**Programming Language**
- Python

**Libraries & Frameworks**
- TensorFlow / Keras
- NumPy & Pandas
- Matplotlib & Plotly
- Scikit-Learn
- Streamlit
- yFinance
- TA — Technical Analysis Library

**Machine Learning / Deep Learning**
- LSTM Neural Networks
- Time Series Forecasting
- MinMaxScaler Normalization
- Sequence Generation (100-day windows)

---

## 📂 Project Structure

```
Stock_price_prediction/
│
├── models/                   ← Saved trained models (.h5) — auto-generated
├── stock/                    ← Data folder
│
├── app.py                    ← Streamlit Web App (Main UI)
├── LSTM.py                   ← LSTM Model + Technical Indicators
├── test.py                   ← Terminal Testing Script
│
└── README.md                 ← Project Documentation
```

---

## 📈 Supported Assets

**🇮🇳 Indian Stocks (NSE)**
| Name | Ticker |
|------|--------|
| Reliance | RELIANCE.NS |
| TCS | TCS.NS |
| Infosys | INFY.NS |
| HDFC Bank | HDFCBANK.NS |
| Wipro | WIPRO.NS |

**🇺🇸 US Stocks**
| Name | Ticker |
|------|--------|
| Apple | AAPL |
| Tesla | TSLA |
| Google | GOOGL |
| Microsoft | MSFT |
| Amazon | AMZN |

**🪙 Cryptocurrency**
| Name | Ticker |
|------|--------|
| Bitcoin | BTC-USD |
| Ethereum | ETH-USD |
| Solana | SOL-USD |
| BNB | BNB-USD |

---

## 📊 Model Workflow

**Step 1: Data Collection**
Historical data collected using Yahoo Finance API (2015 - Present)

**Step 2: Data Preprocessing**
- Missing value handling
- Feature scaling using MinMaxScaler (0–1 range)
- Sequence generation (100-day windows)

**Step 3: Technical Indicators**
- Moving Averages (MA 50, 100, 200)
- RSI — Relative Strength Index (14-day)
- MACD — Moving Average Convergence Divergence
- Bollinger Bands — Volatility Analysis (20-day)

**Step 4: Model Architecture**

```
Input (100 days sequence)
        ↓
LSTM Layer 1 — 50 units  + Dropout 0.2
        ↓
LSTM Layer 2 — 60 units  + Dropout 0.3
        ↓
LSTM Layer 3 — 80 units  + Dropout 0.4
        ↓
LSTM Layer 4 — 120 units + Dropout 0.5
        ↓
Dense Layer  — Output (Price Prediction)
```

**Step 5: Prediction & Visualization**
- Actual vs Predicted price comparison
- Future N-day price forecasting
- Interactive Plotly charts with zoom & hover

**Step 6: AI Signal Generation**
- BUY — Predicted price up >1% & RSI < 65
- SELL — Predicted price down >1% or RSI > 70
- HOLD — Neutral market conditions

---

## ⚡ Model Caching

To avoid retraining on every run, trained models are automatically saved to the `models/` folder as `.h5` files. On future runs for the same asset, the saved model is loaded instantly instead of retraining from scratch — reducing wait time from minutes to seconds. A **"Force retrain"** option is available in the app for generating a fresh model with updated data.

---

## 🧠 Why LSTM?

Traditional ML models struggle with sequential/time-series data. LSTM networks excel at:

- Learning long-term dependencies in data
- Capturing stock market trends and patterns
- Handling time-series data efficiently
- Remembering historical context for future predictions

---

## ▶️ Run Locally

**Clone Repository**
```bash
git clone https://github.com/yourusername/Stock_price_prediction.git
cd Stock_price_prediction
```

**Install Dependencies**
```bash
pip install streamlit yfinance tensorflow scikit-learn matplotlib plotly pandas numpy ta
```

**Start Web Application**
```bash
streamlit run app.py
```

**Run Terminal Test**
```bash
python test.py
```

---

## 📉 Model Performance Metrics

| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error — average prediction error |
| RMSE | Root Mean Square Error — penalizes large errors |

---

## 🔭 Future Improvements

- [ ] Real-time stock prediction
- [ ] Multi-stock comparison dashboard
- [ ] Sentiment Analysis from financial news
- [ ] Transformer-based forecasting models
- [ ] Deployment on AWS / GCP
- [ ] Mobile-responsive UI

---

## 👨‍💻 Author

Ravi Pratap Singh
Aspiring AI/ML Engineer | Deep Learning Enthusiast

- GitHub: [github.com/ravisingh99712](https://github.com/ravisingh99712)
- LinkedIn: [linkedin.com/in/ravi-pratap-singh-8012752a7](https://www.linkedin.com/in/ravi-pratap-singh-8012752a7)

---

⭐ If you found this project useful, consider giving it a star on GitHub!