# data_fetcher.py
# ─────────────────────────────────────────────────────────────────────────────
# All data-retrieval logic.  Wraps yfinance so the rest of the app never
# imports yfinance directly — easy to swap data source later.
# ─────────────────────────────────────────────────────────────────────────────

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# ── Low-level fetch ───────────────────────────────────────────────────────────

def fetch_historical(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download OHLCV history for *ticker* using yfinance.

    Tries two methods:
      1. Ticker.history()   — preferred (newer yfinance + curl_cffi)
      2. yf.download()      — fallback for all other setups

    Raises ValueError if both methods fail or return empty data.
    """
    ticker = ticker.strip().upper()
    df     = None

    # ── Method 1: Ticker.history() ──────────────────────────────────────────
    try:
        stock = yf.Ticker(ticker)
        df    = stock.history(period=period, interval=interval, auto_adjust=True)
    except Exception:
        df = None

    # ── Method 2: yf.download() fallback ────────────────────────────────────
    if df is None or df.empty:
        try:
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                show_errors=False,
                threads=False,
            )
            # yf.download returns MultiIndex columns for a single ticker — flatten
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
        except Exception as exc:
            raise ValueError(f"yfinance error for '{ticker}': {exc}") from exc

    if df is None or df.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. "
            "Check the ticker symbol (e.g. RELIANCE.NS, TCS.NS, AAPL)."
        )

    # Keep only standard OHLCV columns
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df   = df[keep].copy()

    # Remove timezone info
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df.dropna(subset=["Close"], inplace=True)
    return df


# ── Quote / snapshot ──────────────────────────────────────────────────────────

def fetch_quote(ticker: str) -> dict:
    """
    Fetch a real-time-ish snapshot for *ticker*.
    Falls back gracefully if .info is unavailable.
    """
    ticker = ticker.strip().upper()
    stock  = yf.Ticker(ticker)

    try:
        info = stock.info
        if not isinstance(info, dict):
            info = {}
    except Exception:
        info = {}

    price = (
        info.get("currentPrice")
        or info.get("regularMarketPrice")
        or info.get("previousClose")
        or 0.0
    )
    prev_close = info.get("previousClose") or info.get("regularMarketPreviousClose") or price

    change     = float(price) - float(prev_close)
    change_pct = (change / float(prev_close) * 100) if prev_close else 0.0

    return {
        "ticker":         ticker,
        "name":           info.get("longName") or info.get("shortName") or ticker,
        "current_price":  round(float(price),      2),
        "previous_close": round(float(prev_close), 2),
        "open":           round(float(info.get("open") or info.get("regularMarketOpen") or price), 2),
        "day_high":       round(float(info.get("dayHigh") or info.get("regularMarketDayHigh") or price), 2),
        "day_low":        round(float(info.get("dayLow")  or info.get("regularMarketDayLow")  or price), 2),
        "volume":         int(info.get("volume") or info.get("regularMarketVolume") or 0),
        "avg_volume":     int(info.get("averageVolume") or 0),
        "market_cap":     info.get("marketCap"),
        "pe_ratio":       info.get("trailingPE") or info.get("forwardPE"),
        "52w_high":       info.get("fiftyTwoWeekHigh"),
        "52w_low":        info.get("fiftyTwoWeekLow"),
        "change":         round(change,     2),
        "change_pct":     round(change_pct, 2),
        "currency":       info.get("currency") or "USD",
    }


# ── Combined fetch (history + quote) ─────────────────────────────────────────

def fetch_stock_data(ticker: str, period: str = "1y") -> dict:
    """
    Single entry-point used by analyzer.py.
    Returns { 'quote', 'history', 'ticker', 'error' }
    """
    result = {"ticker": ticker.strip().upper(), "quote": None, "history": None, "error": None}

    try:
        result["history"] = fetch_historical(ticker, period=period)
    except ValueError as exc:
        result["error"] = str(exc)
        return result

    def _quote_from_history(df):
        last_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else last_close
        is_india   = str(ticker).upper().endswith(".NS") or str(ticker).upper().endswith(".BO")
        return {
            "ticker":         ticker.strip().upper(),
            "name":           ticker.strip().upper(),
            "current_price":  round(last_close, 2),
            "previous_close": round(prev_close, 2),
            "open":           round(float(df["Open"].iloc[-1]),   2),
            "day_high":       round(float(df["High"].iloc[-1]),   2),
            "day_low":        round(float(df["Low"].iloc[-1]),    2),
            "volume":         int(df["Volume"].iloc[-1]),
            "avg_volume":     int(df["Volume"].mean()),
            "market_cap":     None,
            "pe_ratio":       None,
            "52w_high":       round(float(df["High"].max()), 2),
            "52w_low":        round(float(df["Low"].min()),  2),
            "change":         round(last_close - prev_close, 2),
            "change_pct":     round((last_close - prev_close) / prev_close * 100, 2),
            "currency":       "INR" if is_india else "USD",
        }

    try:
        quote = fetch_quote(ticker)
        # If .info returned zeroes, build from history
        if quote["current_price"] == 0.0:
            quote = _quote_from_history(result["history"])
        result["quote"] = quote
    except Exception:
        result["quote"] = _quote_from_history(result["history"])

    return result


# ── Multi-ticker fetch ────────────────────────────────────────────────────────

def fetch_multiple_stocks(tickers: list, period: str = "1y") -> dict:
    results = {}
    for t in tickers:
        t = t.strip().upper()
        if t:
            results[t] = fetch_stock_data(t, period=period)
    return results


# ── Backtesting data helper ───────────────────────────────────────────────────

def fetch_for_backtest(ticker: str, period: str = "2y") -> pd.DataFrame:
    return fetch_historical(ticker, period=period, interval="1d")
