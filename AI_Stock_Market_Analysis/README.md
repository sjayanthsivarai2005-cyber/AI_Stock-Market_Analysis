# AI-Based Stock Market Analysis System

A beginner-friendly Python + Streamlit project that downloads historical stock data, calculates technical indicators, visualizes price movement, and uses a Random Forest classifier to estimate the next-period direction (up/down).

## Features
- Search stocks using ticker symbols
- Historical OHLCV data from Yahoo Finance
- 20-day and 50-day Simple Moving Averages (SMA)
- Relative Strength Index (RSI)
- Moving Average Convergence Divergence (MACD)
- Random Forest direction classification
- Holdout accuracy display
- Interactive charts and CSV export

## Requirements
- Python 3.10 or newer
- Internet connection

## Setup (Windows PowerShell)

```powershell
# 1. Open this project folder
cd path\to\AI_Stock_Market_Analysis

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
.\venv\Scripts\Activate.ps1

# 4. Install packages
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Run the app
streamlit run app.py
```

Your browser should open the dashboard. If it does not, open the local URL printed in the terminal.

## Example tickers
- US: `AAPL`, `MSFT`, `GOOGL`
- India: `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`

## Project structure

```text
AI_Stock_Market_Analysis/
├── app.py
├── requirements.txt
└── README.md
```

## How the AI component works
1. The app calculates daily return, RSI, MACD, MACD signal, SMA 20, SMA 50, and volume.
2. It labels each row based on whether the following period's closing price is higher.
3. A Random Forest classifier learns from the earlier 80% of the time-ordered observations.
4. It evaluates on the later 20% and estimates the direction for the latest available row.

This is a learning demonstration. It does not account for transaction costs, slippage, corporate actions beyond adjusted prices, or all forms of market risk. Model confidence is not a probability that a trade will make money. Do not use this app as the sole basis for investment decisions.
