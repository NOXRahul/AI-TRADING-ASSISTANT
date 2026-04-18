# utils.py
# ─────────────────────────────────────────────
# Helper / utility functions used across the app
# ─────────────────────────────────────────────

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# ── Colour coding ──────────────────────────────────────────────────────────────

def signal_color(signal: str) -> str:
    """Return a CSS hex colour for BUY / SELL / HOLD."""
    mapping = {
        "BUY":  "#00C853",   # vivid green
        "SELL": "#D50000",   # vivid red
        "HOLD": "#FF6D00",   # amber
    }
    return mapping.get(signal.upper(), "#9E9E9E")


def score_color(score: float) -> str:
    """
    Map a 0-10 trade score to a traffic-light colour.
      0-3  → red (poor)
      4-6  → amber (neutral)
      7-10 → green (good)
    """
    if score >= 7:
        return "#00C853"
    elif score >= 4:
        return "#FF6D00"
    else:
        return "#D50000"


# ── Formatting helpers ─────────────────────────────────────────────────────────

def format_currency(value: float, symbol: str = "₹") -> str:
    """Return a neatly formatted currency string, e.g. ₹1,234.56"""
    if value is None or np.isnan(value):
        return "N/A"
    return f"{symbol}{value:,.2f}"


def format_number(value: float, decimals: int = 2) -> str:
    """Return a number formatted with commas and fixed decimals."""
    if value is None or np.isnan(value):
        return "N/A"
    return f"{value:,.{decimals}f}"


def format_percent(value: float) -> str:
    """Return a percentage string with sign, e.g. +3.45%"""
    if value is None or np.isnan(value):
        return "N/A"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}%"


# ── Date helpers ───────────────────────────────────────────────────────────────

def get_date_range(period_days: int):
    """Return (start_date_str, end_date_str) for the last N calendar days."""
    end   = datetime.today()
    start = end - timedelta(days=period_days)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


# ── Data validation ────────────────────────────────────────────────────────────

def validate_dataframe(df: pd.DataFrame, min_rows: int = 30) -> tuple[bool, str]:
    """
    Check that *df* is a non-empty DataFrame with enough rows.
    Returns (is_valid: bool, message: str).
    """
    if df is None or not isinstance(df, pd.DataFrame):
        return False, "No data returned — the ticker may be invalid."
    if df.empty:
        return False, "DataFrame is empty — no price history found."
    if len(df) < min_rows:
        return False, (
            f"Only {len(df)} rows of data — need at least {min_rows} "
            "for reliable indicator calculation."
        )
    return True, "OK"


# ── Risk helpers ───────────────────────────────────────────────────────────────

def calculate_risk_reward(
    entry: float,
    stop_loss: float,
    target: float,
) -> dict:
    """
    Given entry, stop-loss and target prices return a risk/reward dict.

    Returns
    -------
    {
        'risk_pct'     : float  – % downside to stop loss
        'reward_pct'   : float  – % upside to target
        'rr_ratio'     : float  – reward / risk
        'viable'       : bool   – True if RR >= 1.5
    }
    """
    if entry <= 0 or stop_loss <= 0 or target <= 0:
        return {"risk_pct": 0, "reward_pct": 0, "rr_ratio": 0, "viable": False}

    risk   = abs(entry - stop_loss)
    reward = abs(target - entry)

    risk_pct   = (risk   / entry) * 100
    reward_pct = (reward / entry) * 100
    rr_ratio   = (reward / risk) if risk > 0 else 0

    return {
        "risk_pct":   round(risk_pct,   2),
        "reward_pct": round(reward_pct, 2),
        "rr_ratio":   round(rr_ratio,   2),
        "viable":     rr_ratio >= 1.5,
    }


def calculate_stop_loss(price: float, atr: float, multiplier: float = 1.5) -> float:
    """ATR-based stop loss: price − (multiplier × ATR)."""
    return round(price - multiplier * atr, 2)


def calculate_target(price: float, atr: float, multiplier: float = 3.0) -> float:
    """ATR-based target: price + (multiplier × ATR)."""
    return round(price + multiplier * atr, 2)


# ── Volatility ─────────────────────────────────────────────────────────────────

def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
    """
    Average True Range over *period* bars.
    Expects a DataFrame with 'High', 'Low', 'Close' columns.
    """
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"]

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low  - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=period).mean().iloc[-1]
    return float(atr) if not np.isnan(atr) else 0.0


# ── Price change ───────────────────────────────────────────────────────────────

def price_change_pct(series: pd.Series, periods: int = 1) -> float:
    """Percentage change over the last *periods* bars."""
    if len(series) < periods + 1:
        return 0.0
    old = series.iloc[-(periods + 1)]
    new = series.iloc[-1]
    if old == 0:
        return 0.0
    return round(((new - old) / old) * 100, 2)


# ── Volume helpers ─────────────────────────────────────────────────────────────

def is_volume_spike(df: pd.DataFrame, lookback: int = 20, threshold: float = 1.5) -> bool:
    """Return True if today's volume is > threshold × average of last *lookback* days."""
    if len(df) < lookback + 1:
        return False
    avg_vol  = df["Volume"].iloc[-lookback:-1].mean()
    last_vol = df["Volume"].iloc[-1]
    return bool(last_vol > threshold * avg_vol)


def volume_ratio(df: pd.DataFrame, lookback: int = 20) -> float:
    """Current volume / average volume over *lookback* bars."""
    if len(df) < lookback + 1:
        return 1.0
    avg_vol  = df["Volume"].iloc[-lookback:-1].mean()
    last_vol = df["Volume"].iloc[-1]
    if avg_vol == 0:
        return 1.0
    return round(last_vol / avg_vol, 2)
