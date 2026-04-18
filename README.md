# 📈 AI Trading Decision Assistant

A **production-ready** trading analysis tool that fetches real stock data, computes
technical indicators, scores the trade out of 10, and outputs a clear BUY / SELL / HOLD
signal — all in a clean Streamlit UI.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Live Data** | Yahoo Finance via `yfinance` — works for NSE, BSE, NYSE, NASDAQ |
| **Indicators** | RSI, MACD, SMA-20/50/200, EMA-9/21, VWAP, Bollinger Bands, Stochastic |
| **AI Scoring** | Confluence-based 0-10 trade score |
| **Decision Engine** | BUY / SELL / HOLD with confidence % and plain-English explanation |
| **Risk/Reward** | ATR-based stop-loss, target, and R:R ratio |
| **Multi-Stock** | Compare N stocks; best opportunity highlighted automatically |
| **Backtester** | MA-crossover (Golden/Death Cross) back-test with equity curve |
| **Charts** | Interactive Plotly candlestick + MAs + VWAP + BB + RSI + MACD |
| **Color Coding** | Green = BUY, Red = SELL, Amber = HOLD — everywhere |

---

## 🚀 Quick Start

### 1. Clone / Download

```bash
git clone <your-repo-url>
cd trading_assistant
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** automatically.

---

## 📁 File Structure

```
trading_assistant/
├── app.py            ← Streamlit UI (all three modes)
├── data_fetcher.py   ← yfinance wrappers (history + quote)
├── analyzer.py       ← Scoring, decision, backtest engine
├── indicators.py     ← RSI, MACD, MA, VWAP, BB, Stochastic
├── utils.py          ← Formatting, risk helpers, ATR
├── requirements.txt
└── README.md
```

---

## 🧭 App Modes

### 1. Single Stock
Enter any ticker → click **Analyse** → get full report:
- Price + intraday change
- All indicator readings
- Trade score (0-10) + signal badge
- Stop loss, target, R:R ratio
- Explanation bullets + risk warnings
- Interactive chart (candlestick, MAs, RSI, MACD)

### 2. Multi-Stock Compare
Paste comma-separated tickers → click **Compare All**:
- Summary table with colour-coded signals
- Best opportunity highlighted
- Expandable detailed view for each stock

### 3. Backtester
Pick ticker + fast/slow MA periods → click **Run Backtest**:
- Win rate, total return, alpha vs buy-and-hold
- Equity curve chart
- Trade-by-trade log

---

## 📊 Ticker Symbol Guide

| Exchange | Format | Examples |
|---|---|---|
| NSE India | `SYMBOL.NS` | `RELIANCE.NS`, `TCS.NS`, `INFY.NS` |
| BSE India | `SYMBOL.BO` | `RELIANCE.BO` |
| US / NYSE / NASDAQ | Plain | `AAPL`, `MSFT`, `TSLA`, `GOOGL` |
| US ETFs | Plain | `SPY`, `QQQ`, `GLD` |
| Crypto (USD) | `SYMBOL-USD` | `BTC-USD`, `ETH-USD` |

---

## ⚙️ Scoring Logic

| Indicator Condition | Points |
|---|---|
| RSI ≤ 35 (oversold) | +1.5 |
| RSI 35-65 (neutral) | +0.5 |
| RSI ≥ 65 (overbought) | -1.0 |
| MACD bullish (line > signal) | +1.5 |
| Fresh MACD crossover | +0.5 bonus |
| Price > SMA50 > SMA200 | +2.0 |
| Price < SMA50 < SMA200 | -2.0 |
| Price above VWAP | +1.0 |
| Price at BB lower band | +0.5 |
| Price at BB upper band | -0.5 |
| Volume spike (>1.5× avg) | +0.5 |
| Stochastic oversold (<20) | +0.5 |
| Price > SMA200 | +0.5 |

**Score ≥ 7.0 + MACD Bullish → BUY**  
**Score ≤ 3.5 + MACD Bearish → SELL**  
**Otherwise → HOLD**

---

## ⚠️ Disclaimer

This tool is for **educational purposes only**.  
It is **not** financial advice.  
Always do your own research and consult a registered financial advisor before trading.

---

## 🛠 Tech Stack

- **Python 3.10+**
- **yfinance** — market data
- **pandas / numpy** — data processing
- **Streamlit** — web UI
- **Plotly** — interactive charts
