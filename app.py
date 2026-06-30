import os
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from LSTM import (load_data, load_data_timeframe, get_stock_info,
                  add_technical_indicators, get_ai_signal,
                  train_and_predict, predict_future,
                  ASSETS, TIMEFRAMES, get_model_path)

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(page_title="AI Financial Market Prediction System",
                   page_icon="📊", layout="wide")

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .block-container { padding-top: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3d);
        border: 1px solid #2d3250;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        margin: 4px;
    }
    .metric-label { color: #8b9bb4; font-size: 12px; margin-bottom: 6px; }
    .metric-value { color: #ffffff; font-size: 20px; font-weight: bold; }
    .signal-box {
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        font-size: 28px;
        font-weight: 900;
        margin: 4px;
    }
    .asset-type-box {
        background: #1a2744;
        border: 1px solid #2d3250;
        border-radius: 8px;
        padding: 10px 16px;
        color: #4fc3f7;
        font-weight: 600;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.markdown("# 📊 AI Financial Market Prediction System")
st.markdown("---")

# ── Asset Selection ───────────────────────────────────────────
asset_name = st.selectbox("Select Asset", list(ASSETS.keys()))
asset      = ASSETS[asset_name]
ticker     = asset["ticker"]
currency   = asset["currency"]
asset_type = asset["type"]

st.markdown(f'<div class="asset-type-box">Selected Asset Type: {asset_type}</div>', unsafe_allow_html=True)
force_retrain = st.checkbox("🔄 Force retrain model (ignore saved model)", value=False)

# ── Timeframe ─────────────────────────────────────────────────
st.markdown("**Select Chart Timeframe**")
tf_cols  = st.columns(len(TIMEFRAMES))
selected_tf = st.session_state.get("timeframe", "1 Month")
for i, (label, _) in enumerate(TIMEFRAMES.items()):
    if tf_cols[i].button(label, use_container_width=True,
                         type="primary" if selected_tf == label else "secondary"):
        st.session_state["timeframe"] = label
        selected_tf = label

period = TIMEFRAMES[selected_tf]

# ── Load Timeframe Data ───────────────────────────────────────
with st.spinner("Loading market data..."):
    df_tf = load_data_timeframe(ticker, period=period)

# ── Latest Market Data Table ──────────────────────────────────
st.markdown("---")
st.subheader("📊 Latest Market Data")
display_cols = ["Date", "Close", "High", "Low", "Open", "Volume"]
available    = [c for c in display_cols if c in df_tf.columns]
st.dataframe(df_tf[available].tail(10).sort_values("Date", ascending=False)
             .reset_index(drop=True), use_container_width=True)

# ── Candlestick Chart ─────────────────────────────────────────
st.subheader(f"🕯️ Candlestick Chart")
fig_candle = go.Figure(data=[go.Candlestick(
    x=df_tf["Date"],
    open=df_tf["Open"].squeeze(),
    high=df_tf["High"].squeeze(),
    low=df_tf["Low"].squeeze(),
    close=df_tf["Close"].squeeze(),
    increasing_line_color="#00c853",
    decreasing_line_color="#ff1744",
    name=asset_name
)])
fig_candle.update_layout(template="plotly_dark", height=450,
                         xaxis_title="Date", yaxis_title=f"Price ({currency})",
                         xaxis_rangeslider_visible=False, hovermode="x unified")
st.plotly_chart(fig_candle, use_container_width=True)

# ── Load Full Data + Technical Indicators ─────────────────────
st.markdown("---")
with st.spinner("Loading full historical data..."):
    df_full = load_data(ticker)
    df_full = add_technical_indicators(df_full)

# ── Historical Closing Price ──────────────────────────────────
st.subheader("📈 Historical Closing Price")
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(x=df_full["Date"], y=df_full["Close"].squeeze(),
                              name="Close Price", line=dict(color="#4fc3f7", width=1.5)))
fig_hist.update_layout(template="plotly_dark", height=400,
                       xaxis_title="Date", yaxis_title=f"Price ({currency})", hovermode="x unified")
st.plotly_chart(fig_hist, use_container_width=True)

# ── Moving Average Analysis ───────────────────────────────────
st.subheader("📉 Moving Average Analysis")
fig_ma = go.Figure()
fig_ma.add_trace(go.Scatter(x=df_full["Date"], y=df_full["Close"].squeeze(),
                            name="Close Price", line=dict(color="#4fc3f7", width=1.5)))
fig_ma.add_trace(go.Scatter(x=df_full["Date"], y=df_full["MA50"],
                            name="50-Day MA",  line=dict(color="#f0c040", width=1.2, dash="dot")))
fig_ma.add_trace(go.Scatter(x=df_full["Date"], y=df_full["MA100"],
                            name="100-Day MA", line=dict(color="#ff6b6b", width=1.2, dash="dot")))
fig_ma.add_trace(go.Scatter(x=df_full["Date"], y=df_full["MA200"],
                            name="200-Day MA", line=dict(color="#51cf66", width=1.2, dash="dot")))
fig_ma.update_layout(template="plotly_dark", height=420,
                     xaxis_title="Date", yaxis_title=f"Price ({currency})", hovermode="x unified")
st.plotly_chart(fig_ma, use_container_width=True)

# ── Bollinger Bands ───────────────────────────────────────────
st.subheader("📊 Bollinger Bands")
fig_bb = go.Figure()
fig_bb.add_trace(go.Scatter(x=df_full["Date"], y=df_full["BB_High"],
                            name="Upper Band", line=dict(color="#ff6b6b", width=1)))
fig_bb.add_trace(go.Scatter(x=df_full["Date"], y=df_full["BB_Mid"],
                            name="Middle Band", line=dict(color="#ffffff", width=1)))
fig_bb.add_trace(go.Scatter(x=df_full["Date"], y=df_full["BB_Low"],
                            name="Lower Band", line=dict(color="#51cf66", width=1),
                            fill="tonexty", fillcolor="rgba(81,207,102,0.05)"))
fig_bb.add_trace(go.Scatter(x=df_full["Date"], y=df_full["Close"].squeeze(),
                            name="Close", line=dict(color="#4fc3f7", width=1.5)))
fig_bb.update_layout(template="plotly_dark", height=400,
                     xaxis_title="Date", yaxis_title=f"Price ({currency})", hovermode="x unified")
st.plotly_chart(fig_bb, use_container_width=True)

# ── RSI ───────────────────────────────────────────────────────
st.subheader("📈 RSI — Relative Strength Index")
fig_rsi = go.Figure()
fig_rsi.add_trace(go.Scatter(x=df_full["Date"], y=df_full["RSI"],
                             name="RSI", line=dict(color="#7b2ff7", width=1.5)))
fig_rsi.add_hline(y=70, line_dash="dash", line_color="red",   annotation_text="Overbought (70)")
fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")
fig_rsi.update_layout(template="plotly_dark", height=300,
                      xaxis_title="Date", yaxis_title="RSI", hovermode="x unified")
st.plotly_chart(fig_rsi, use_container_width=True)

# ── MACD ──────────────────────────────────────────────────────
st.subheader("📊 MACD")
fig_macd = go.Figure()
fig_macd.add_trace(go.Scatter(x=df_full["Date"], y=df_full["MACD"],
                              name="MACD",   line=dict(color="#4fc3f7", width=1.5)))
fig_macd.add_trace(go.Scatter(x=df_full["Date"], y=df_full["MACD_Signal"],
                              name="Signal", line=dict(color="#ff6b6b", width=1.5)))
fig_macd.update_layout(template="plotly_dark", height=300,
                       xaxis_title="Date", yaxis_title="MACD", hovermode="x unified")
st.plotly_chart(fig_macd, use_container_width=True)

# ── LSTM Training ─────────────────────────────────────────────
st.markdown("---")
st.subheader("🤖 LSTM Neural Network Prediction")

model_exists = os.path.exists(get_model_path(ticker)) and not force_retrain
if model_exists:
    st.info("⚡ Loading pre-trained model...")
    spinner_msg = "Loading saved model..."
else:
    st.info("⏳ Training LSTM model — this may take 2–4 minutes. Please wait...")
    spinner_msg = "Training in progress..."

with st.spinner(spinner_msg):
    y_test, y_pred, model, scaler = train_and_predict(df_full, ticker=ticker, force_retrain=force_retrain)

st.success("✅ Model ready!")

# ── Stock Info + AI Signal ────────────────────────────────────
info           = get_stock_info(ticker, currency)
predicted_next = float(y_pred.flatten()[-1])
signal, color, change_pct = get_ai_signal(df_full, predicted_next)

st.subheader(f"📋 {info['name']} — Market Summary")
c1, c2, c3, c4, c5 = st.columns(5)

def metric_card(col, label, value):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>""", unsafe_allow_html=True)

curr      = info["currency"]
cur_price = f"{curr}{info['current']}"   if info['current']    != 'N/A' else 'N/A'
high_52   = f"{curr}{info['high_52']}"   if info['high_52']    != 'N/A' else 'N/A'
low_52    = f"{curr}{info['low_52']}"    if info['low_52']     != 'N/A' else 'N/A'
pred_show = f"{curr}{predicted_next:.2f}"
cap       = f"${info['market_cap']/1e9:.1f}B" if isinstance(info['market_cap'], (int, float)) else 'N/A'

metric_card(c1, "Current Price",   cur_price)
metric_card(c2, "Predicted Price", pred_show)
metric_card(c3, "52-Week High",    high_52)
metric_card(c4, "52-Week Low",     low_52)
metric_card(c5, "Market Cap",      cap)

# ── BUY/SELL/HOLD Signal ──────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
s1, s2 = st.columns(2)
s1.markdown(f"""
<div class="signal-box" style="background:{color}22; border: 2px solid {color};">
    <div style="color:{color}; font-size:16px; margin-bottom:6px;">🤖 AI Signal</div>
    <div style="color:{color};">● {signal}</div>
</div>""", unsafe_allow_html=True)

change_color = "#00c853" if change_pct > 0 else "#ff1744"
s2.markdown(f"""
<div class="signal-box" style="background:#1e2130; border: 2px solid #2d3250;">
    <div style="color:#8b9bb4; font-size:16px; margin-bottom:6px;">📈 Prediction Change</div>
    <div style="color:{change_color};">{change_pct:+.2f}%</div>
</div>""", unsafe_allow_html=True)

# ── Actual vs Predicted ───────────────────────────────────────
st.markdown("---")
st.subheader("🎯 Actual vs Predicted Price")
fig_pred = go.Figure()
fig_pred.add_trace(go.Scatter(y=y_test, name="Actual Price",
                              line=dict(color="#4fc3f7", width=1.5)))
fig_pred.add_trace(go.Scatter(y=y_pred.flatten(), name="Predicted Price",
                              line=dict(color="#ff6b6b", width=1.5, dash="dash")))
fig_pred.update_layout(template="plotly_dark", height=450,
                       xaxis_title="Time", yaxis_title=f"Price ({currency})", hovermode="x unified")
st.plotly_chart(fig_pred, use_container_width=True)

# ── Future Forecast ───────────────────────────────────────────
st.subheader("🔮 Future 30-Day Price Forecast")
with st.spinner("Generating future predictions..."):
    future_dates, future_preds = predict_future(model, df_full, scaler, days=30)

fig_future = go.Figure()
fig_future.add_trace(go.Scatter(x=df_full["Date"].tail(100),
                                y=df_full["Close"].squeeze().tail(100),
                                name="Historical", line=dict(color="#4fc3f7", width=1.5)))
fig_future.add_trace(go.Scatter(x=future_dates, y=future_preds,
                                name="Forecast",
                                line=dict(color="#f0c040", width=2, dash="dot"),
                                fill="tozeroy", fillcolor="rgba(240,192,64,0.05)"))
fig_future.update_layout(template="plotly_dark", height=400,
                         xaxis_title="Date", yaxis_title=f"Price ({currency})", hovermode="x unified")
st.plotly_chart(fig_future, use_container_width=True)

# ── Model Performance ─────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Model Performance")
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

m1, m2, m3, m4 = st.columns(4)
metric_card(m1, "MAE",                f"{currency}{mae:.2f}")
metric_card(m2, "RMSE",               f"{currency}{rmse:.2f}")
metric_card(m3, "Total Trading Days", f"{len(df_full):,}")
metric_card(m4, "Asset Type",         asset_type)

# ── CSV Download ──────────────────────────────────────────────
st.markdown("---")
future_df = pd.DataFrame({"Date": future_dates, "Predicted Price": future_preds.round(2)})
csv = future_df.to_csv(index=False).encode("utf-8")
st.download_button(label="📥 Download Future Predictions (CSV)",
                   data=csv,
                   file_name=f"{asset_name}_predictions.csv",
                   mime="text/csv",
                   use_container_width=True)