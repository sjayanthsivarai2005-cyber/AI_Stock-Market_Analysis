import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AI Stock Market Analysis", page_icon="📈", layout="wide")
st.title("📈 AI-Based Stock Market Analysis System")
st.caption("Educational market analysis using historical prices and a machine-learning model. Not investment advice.")

with st.sidebar:
    st.header("Analysis settings")
    ticker = st.text_input("Stock ticker", "AAPL").strip().upper()
    period = st.selectbox("Historical period", ["6mo", "1y", "2y", "5y"], index=1)
    interval = st.selectbox("Data interval", ["1d", "1wk"], index=0)
    run = st.button("Analyze stock", type="primary", use_container_width=True)

@st.cache_data(ttl=900)
def load_data(symbol, selected_period, selected_interval):
    data = yf.download(symbol, period=selected_period, interval=selected_interval,
                       auto_adjust=True, progress=False)
    if data.empty:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna()

def add_indicators(df):
    df = df.copy()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI_14"] = 100 - (100 / (1 + rs))
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Daily_Return"] = df["Close"].pct_change()
    return df

def train_direction_model(df):
    features = ["Daily_Return", "RSI_14", "MACD", "MACD_signal", "SMA_20", "SMA_50", "Volume"]
    model_data = df[features + ["Close"]].copy()
    model_data["Target"] = (model_data["Close"].shift(-1) > model_data["Close"]).astype(int)
    model_data = model_data.replace([np.inf, -np.inf], np.nan).dropna()
    if len(model_data) < 50:
        return None, None, None, None
    X = model_data[features]
    y = model_data["Target"]
    split = int(len(model_data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42,
                                   class_weight="balanced")
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test)) if len(X_test) else None
    latest = df[features].replace([np.inf, -np.inf], np.nan).dropna().tail(1)
    prediction = int(model.predict(latest)[0]) if not latest.empty else None
    probability = model.predict_proba(latest)[0] if not latest.empty else None
    return model, score, prediction, probability

if run:
    if not ticker:
        st.error("Enter a stock ticker.")
        st.stop()
    with st.spinner(f"Downloading {ticker} market data..."):
        raw = load_data(ticker, period, interval)
    if raw.empty:
        st.error("No data found. Check the ticker symbol and try again.")
        st.stop()

    data = add_indicators(raw)
    latest = data.iloc[-1]
    previous = data["Close"].iloc[-2] if len(data) > 1 else latest["Close"]
    change = (latest["Close"] - previous) / previous * 100 if previous else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest close", f"{latest['Close']:.2f}", f"{change:+.2f}%")
    c2.metric("RSI (14)", f"{latest['RSI_14']:.1f}" if pd.notna(latest["RSI_14"]) else "N/A")
    c3.metric("MACD", f"{latest['MACD']:.3f}" if pd.notna(latest["MACD"]) else "N/A")
    c4.metric("Trading volume", f"{latest['Volume']:,.0f}")

    st.subheader(f"{ticker} — price and moving averages")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"],
                                 low=data["Low"], close=data["Close"], name="Price"))
    fig.add_trace(go.Scatter(x=data.index, y=data["SMA_20"], name="SMA 20"))
    fig.add_trace(go.Scatter(x=data.index, y=data["SMA_50"], name="SMA 50"))
    fig.update_layout(height=520, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("RSI indicator")
        rsi_fig = go.Figure()
        rsi_fig.add_trace(go.Scatter(x=data.index, y=data["RSI_14"], name="RSI"))
        rsi_fig.add_hline(y=70, line_dash="dash")
        rsi_fig.add_hline(y=30, line_dash="dash")
        rsi_fig.update_layout(height=300, yaxis_range=[0, 100])
        st.plotly_chart(rsi_fig, use_container_width=True)
    with right:
        st.subheader("MACD indicator")
        macd_fig = go.Figure()
        macd_fig.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD"))
        macd_fig.add_trace(go.Scatter(x=data.index, y=data["MACD_signal"], name="Signal"))
        macd_fig.update_layout(height=300)
        st.plotly_chart(macd_fig, use_container_width=True)

    st.subheader("🤖 Machine-learning direction estimate")
    model, score, prediction, probability = train_direction_model(data)
    if model is None or prediction is None:
        st.warning("Not enough clean historical data to train the model. Select a longer period.")
    else:
        label = "UP" if prediction == 1 else "DOWN"
        confidence = float(probability[prediction]) * 100
        a, b = st.columns(2)
        a.metric("Next-period direction estimate", label)
        b.metric("Model confidence", f"{confidence:.1f}%")
        st.caption(f"Chronological holdout accuracy: {score:.1%}" if score is not None else
                   "Accuracy unavailable.")
        st.info("This is a simple educational classification model, not a reliable price forecast. "
                "Historical test accuracy does not guarantee future performance.")

    st.subheader("Recent market data")
    st.dataframe(data.tail(20).sort_index(ascending=False), use_container_width=True)
    st.download_button("Download analysis as CSV", data.to_csv().encode("utf-8"),
                       file_name=f"{ticker}_stock_analysis.csv", mime="text/csv")
else:
    st.info("Enter a ticker in the sidebar and click **Analyze stock** to begin.")
    st.markdown("""
    **Example tickers**
    - US: `AAPL` (Apple), `MSFT` (Microsoft), `GOOGL` (Alphabet)
    - India: `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`

    **Included modules:** historical market data, SMA, RSI, MACD, Random Forest direction classification,
    interactive charts, and CSV export.
    """)
