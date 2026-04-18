# indicators.py
# ─────────────────────────────────────────────────────────────────────────────
# All technical indicator calculations.
# Every function accepts a pandas DataFrame (OHLCV) and returns a value or
# a new column Series.  Calculated manually (no third-party TA lib needed).
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np


# ── Simple / Exponential Moving Averages ─────────────────────────────────────

def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average over *period* bars."""
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average over *period* bars (Wilder smoothing)."""
    return series.ewm(span=period, adjust=False).mean()


def get_moving_averages(df: pd.DataFrame) -> dict:
    """
    Calculate SMA-20, SMA-50, SMA-200 and EMA-9, EMA-21 for the Close price.

    Returns a dict with the *current* (last-row) value of each MA and
    the full Series for charting.
    """
    close = df["Close"]

    sma20  = sma(close, 20)
    sma50  = sma(close, 50)
    sma200 = sma(close, 200)
    ema9   = ema(close, 9)
    ema21  = ema(close, 21)

    return {
        # Current scalar values (used in analysis)
        "sma20_val":  round(float(sma20.iloc[-1]),  2) if not sma20.isna().iloc[-1]  else None,
        "sma50_val":  round(float(sma50.iloc[-1]),  2) if not sma50.isna().iloc[-1]  else None,
        "sma200_val": round(float(sma200.iloc[-1]), 2) if not sma200.isna().iloc[-1] else None,
        "ema9_val":   round(float(ema9.iloc[-1]),   2) if not ema9.isna().iloc[-1]   else None,
        "ema21_val":  round(float(ema21.iloc[-1]),  2) if not ema21.isna().iloc[-1]  else None,
        # Full Series for charts
        "sma20":  sma20,
        "sma50":  sma50,
        "sma200": sma200,
        "ema9":   ema9,
        "ema21":  ema21,
    }


# ── RSI ───────────────────────────────────────────────────────────────────────

def calculate_rsi(df: pd.DataFrame, period: int = 14) -> dict:
    """
    Relative Strength Index.

    Returns
    -------
    {
        'value'   : float  – current RSI (0-100)
        'signal'  : str    – 'Oversold' / 'Overbought' / 'Neutral'
        'series'  : Series – full RSI series for charting
    }
    """
    close = df["Close"]
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    # Use EWM (Wilder's smoothing) — same as most charting platforms
    avg_gain = gain.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period, adjust=False).mean()

    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    current = round(float(rsi.iloc[-1]), 2) if not np.isnan(rsi.iloc[-1]) else 50.0

    if current <= 30:
        signal = "Oversold"
    elif current >= 70:
        signal = "Overbought"
    else:
        signal = "Neutral"

    return {"value": current, "signal": signal, "series": rsi}


# ── MACD ──────────────────────────────────────────────────────────────────────

def calculate_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> dict:
    """
    Moving Average Convergence Divergence.

    Returns
    -------
    {
        'macd_line'     : float
        'signal_line'   : float
        'histogram'     : float
        'signal'        : str   – 'Bullish' / 'Bearish'
        'crossover'     : bool  – True if MACD just crossed the signal line
        'macd_series'   : Series
        'signal_series' : Series
        'hist_series'   : Series
    }
    """
    close = df["Close"]

    ema_fast   = ema(close, fast)
    ema_slow   = ema(close, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = ema(macd_line, signal_period)
    histogram  = macd_line - signal_line

    current_macd   = round(float(macd_line.iloc[-1]),   4)
    current_signal = round(float(signal_line.iloc[-1]), 4)
    current_hist   = round(float(histogram.iloc[-1]),   4)

    # Bullish: MACD above signal; crossover: crossed within last 2 bars
    bullish    = current_macd > current_signal
    crossover  = (
        len(macd_line) >= 2
        and (
            (macd_line.iloc[-2] < signal_line.iloc[-2] and macd_line.iloc[-1] > signal_line.iloc[-1])
            or (macd_line.iloc[-2] > signal_line.iloc[-2] and macd_line.iloc[-1] < signal_line.iloc[-1])
        )
    )

    return {
        "macd_line":     current_macd,
        "signal_line":   current_signal,
        "histogram":     current_hist,
        "signal":        "Bullish" if bullish else "Bearish",
        "crossover":     crossover,
        "macd_series":   macd_line,
        "signal_series": signal_line,
        "hist_series":   histogram,
    }


# ── Bollinger Bands ───────────────────────────────────────────────────────────

def calculate_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> dict:
    """
    Bollinger Bands (middle = SMA-20, upper/lower = ±2σ).

    Returns
    -------
    {
        'upper', 'middle', 'lower' : float (current values)
        'pct_b'  : float  – 0-1 position of price inside the bands
        'squeeze': bool   – bands are narrow (volatility low)
        'upper_series', 'middle_series', 'lower_series': Series
    }
    """
    close      = df["Close"]
    middle     = sma(close, period)
    rolling_std = close.rolling(window=period).std()
    upper      = middle + std_dev * rolling_std
    lower      = middle - std_dev * rolling_std

    cur_price  = float(close.iloc[-1])
    cur_upper  = float(upper.iloc[-1])
    cur_lower  = float(lower.iloc[-1])
    cur_middle = float(middle.iloc[-1])

    band_width = cur_upper - cur_lower
    pct_b      = (cur_price - cur_lower) / band_width if band_width != 0 else 0.5

    # Squeeze: current band width < 0.8 × 20-period average band width
    avg_bw  = (upper - lower).rolling(20).mean().iloc[-1]
    squeeze = band_width < 0.8 * float(avg_bw) if not np.isnan(avg_bw) else False

    return {
        "upper":          round(cur_upper,  2),
        "middle":         round(cur_middle, 2),
        "lower":          round(cur_lower,  2),
        "pct_b":          round(pct_b,      4),
        "squeeze":        squeeze,
        "upper_series":   upper,
        "middle_series":  middle,
        "lower_series":   lower,
    }


# ── VWAP ─────────────────────────────────────────────────────────────────────

def calculate_vwap(df: pd.DataFrame) -> dict:
    """
    Volume-Weighted Average Price — calculated intraday style over all
    available data (useful for daily charts as a trend proxy).

    Returns
    -------
    {
        'value'  : float  – current VWAP
        'signal' : str    – 'Above VWAP' / 'Below VWAP'
        'series' : Series
    }
    """
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    vwap_series   = (typical_price * df["Volume"]).cumsum() / df["Volume"].cumsum()

    current_vwap  = round(float(vwap_series.iloc[-1]), 2)
    current_price = float(df["Close"].iloc[-1])

    return {
        "value":  current_vwap,
        "signal": "Above VWAP" if current_price > current_vwap else "Below VWAP",
        "series": vwap_series,
    }


# ── Stochastic Oscillator ─────────────────────────────────────────────────────

def calculate_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> dict:
    """
    Stochastic Oscillator (%K and %D).

    Returns
    -------
    {
        'k': float, 'd': float,
        'signal': str – 'Oversold' / 'Overbought' / 'Neutral'
    }
    """
    low_min  = df["Low"].rolling(k_period).min()
    high_max = df["High"].rolling(k_period).max()

    pct_k = 100 * (df["Close"] - low_min) / (high_max - low_min)
    pct_d = pct_k.rolling(d_period).mean()

    k_val = round(float(pct_k.iloc[-1]), 2) if not np.isnan(pct_k.iloc[-1]) else 50.0
    d_val = round(float(pct_d.iloc[-1]), 2) if not np.isnan(pct_d.iloc[-1]) else 50.0

    if k_val < 20:
        signal = "Oversold"
    elif k_val > 80:
        signal = "Overbought"
    else:
        signal = "Neutral"

    return {"k": k_val, "d": d_val, "signal": signal}


# ── Convenience: compute all indicators in one call ───────────────────────────

def compute_all(df: pd.DataFrame) -> dict:
    """
    Run every indicator and return a single dict with all results.
    Use this in analyzer.py so we only call once per stock.
    """
    return {
        "ma":          get_moving_averages(df),
        "rsi":         calculate_rsi(df),
        "macd":        calculate_macd(df),
        "bb":          calculate_bollinger_bands(df),
        "vwap":        calculate_vwap(df),
        "stoch":       calculate_stochastic(df),
    }
