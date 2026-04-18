# analyzer.py
# ─────────────────────────────────────────────────────────────────────────────
# Core trading-analysis engine.
#
# Workflow
# ────────
#  1.  fetch_stock_data()  →  raw OHLCV + quote
#  2.  compute_all()       →  all technical indicators
#  3.  score_trade()       →  0-10 composite score
#  4.  decision_engine()   →  BUY / SELL / HOLD + explanation
#  5.  run_backtest()      →  simple MA crossover backtest
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from dataclasses import dataclass, field

from indicators import compute_all
from data_fetcher import fetch_stock_data, fetch_for_backtest
from utils import (
    calculate_atr,
    calculate_stop_loss,
    calculate_target,
    calculate_risk_reward,
    volume_ratio,
    is_volume_spike,
    price_change_pct,
    validate_dataframe,
)


# ── Data class for a clean analysis result ────────────────────────────────────

@dataclass
class TradeAnalysis:
    ticker:          str
    company_name:    str
    current_price:   float
    change_pct:      float

    # Indicators
    rsi:             float  = 0.0
    rsi_signal:      str    = "Neutral"
    macd_signal:     str    = "Bearish"
    macd_crossover:  bool   = False
    ma_trend:        str    = "Neutral"       # Bullish / Bearish / Neutral
    vwap_signal:     str    = "Below VWAP"
    bb_signal:       str    = "Neutral"
    stoch_signal:    str    = "Neutral"
    volume_ratio:    float  = 1.0
    volume_spike:    bool   = False

    # Derived
    trend:           str    = "Neutral"       # overall trend
    score:           float  = 5.0             # 0-10
    confidence:      float  = 50.0            # 0-100 %
    signal:          str    = "HOLD"          # BUY / SELL / HOLD
    explanation:     list   = field(default_factory=list)
    warnings:        list   = field(default_factory=list)

    # Risk/reward
    atr:             float  = 0.0
    stop_loss:       float  = 0.0
    target:          float  = 0.0
    risk_reward:     dict   = field(default_factory=dict)

    # Raw data (not displayed directly)
    indicators:      dict   = field(default_factory=dict)
    error:           str    = ""


# ── MA-Trend helper ────────────────────────────────────────────────────────────

def _classify_ma_trend(price: float, ma: dict) -> str:
    """
    Golden cross / death cross logic:
      Bullish  → price > SMA50 > SMA200
      Bearish  → price < SMA50 < SMA200
      Neutral  → anything else
    """
    s50  = ma.get("sma50_val")
    s200 = ma.get("sma200_val")
    e9   = ma.get("ema9_val")
    e21  = ma.get("ema21_val")

    if s50 and s200:
        if price > s50 > s200:
            return "Bullish"
        if price < s50 < s200:
            return "Bearish"

    # Fall back to short-term EMAs if long MAs are unavailable
    if e9 and e21:
        return "Bullish" if e9 > e21 else "Bearish"

    return "Neutral"


# ── BB-position helper ─────────────────────────────────────────────────────────

def _classify_bb(price: float, bb: dict) -> str:
    """Above upper band → Overbought, below lower → Oversold, else Neutral."""
    if price >= bb["upper"]:
        return "Overbought"
    if price <= bb["lower"]:
        return "Oversold"
    return "Neutral"


# ── Core scoring engine ───────────────────────────────────────────────────────

def score_trade(ind: dict, price: float, df: pd.DataFrame) -> tuple[float, list, list]:
    """
    Assign a 0-10 score based on indicator confluence.

    Scoring table
    ─────────────
    RSI oversold  (≤35)          +1.5
    RSI neutral   (35-65)        +0.5
    RSI overbought (≥65)         -1.0
    MACD bullish                 +1.5
    MACD crossover (fresh)       +0.5 bonus
    MA trend bullish             +2.0
    MA trend bearish             -2.0
    VWAP above                   +1.0
    BB oversold                  +0.5
    BB overbought                -0.5
    Volume spike                 +0.5
    Stoch oversold               +0.5
    Stoch overbought             -0.5
    Price > SMA200               +0.5

    Max raw = ~8.5 → normalise to 10.
    """
    reasons  = []   # bullish reasons
    warnings = []   # bearish / risk warnings
    raw      = 5.0  # start at neutral

    rsi   = ind["rsi"]
    macd  = ind["macd"]
    ma    = ind["ma"]
    bb    = ind["bb"]
    vwap  = ind["vwap"]
    stoch = ind["stoch"]

    # ── RSI ──
    if rsi["value"] <= 35:
        raw += 1.5
        reasons.append(f"✅ RSI {rsi['value']:.1f} — oversold, potential reversal upward")
    elif rsi["value"] >= 65:
        raw -= 1.0
        warnings.append(f"⚠️ RSI {rsi['value']:.1f} — overbought, momentum may weaken")
    else:
        raw += 0.5
        reasons.append(f"📊 RSI {rsi['value']:.1f} — neutral zone, no extreme reading")

    # ── MACD ──
    if macd["signal"] == "Bullish":
        raw += 1.5
        reasons.append("✅ MACD above signal line — bullish momentum")
    else:
        raw -= 0.5
        warnings.append("⚠️ MACD below signal line — bearish momentum")

    if macd["crossover"]:
        raw += 0.5
        reasons.append("🚀 Fresh MACD crossover detected — strong momentum signal")

    # ── Moving averages ──
    ma_trend = _classify_ma_trend(price, ma)
    if ma_trend == "Bullish":
        raw += 2.0
        reasons.append("✅ Price above SMA50 > SMA200 — confirmed bullish trend")
    elif ma_trend == "Bearish":
        raw -= 2.0
        warnings.append("🔴 Price below SMA50 < SMA200 — confirmed bearish trend")
    else:
        reasons.append("📊 Moving averages mixed — no clear trend confirmed")

    # ── VWAP ──
    if vwap["signal"] == "Above VWAP":
        raw += 1.0
        reasons.append(f"✅ Price above VWAP ({vwap['value']:.2f}) — institutional buy zone")
    else:
        raw -= 0.5
        warnings.append(f"⚠️ Price below VWAP ({vwap['value']:.2f}) — below institutional avg cost")

    # ── Bollinger Bands ──
    bb_sig = _classify_bb(price, bb)
    if bb_sig == "Oversold":
        raw += 0.5
        reasons.append("✅ Price at lower Bollinger Band — potential bounce zone")
    elif bb_sig == "Overbought":
        raw -= 0.5
        warnings.append("⚠️ Price at upper Bollinger Band — extended, watch for pullback")
    if bb["squeeze"]:
        reasons.append("⚡ Bollinger squeeze detected — breakout may be imminent")

    # ── Volume ──
    vol_ratio = volume_ratio(df)
    vol_spike  = is_volume_spike(df)
    if vol_spike:
        raw += 0.5
        reasons.append(f"✅ Volume spike ({vol_ratio:.1f}× avg) — strong conviction behind move")
    elif vol_ratio < 0.7:
        warnings.append(f"⚠️ Low volume ({vol_ratio:.1f}× avg) — weak participation, less reliable signal")

    # ── Stochastic ──
    if stoch["signal"] == "Oversold":
        raw += 0.5
        reasons.append(f"✅ Stochastic %K {stoch['k']:.1f} — oversold, watch for reversal")
    elif stoch["signal"] == "Overbought":
        raw -= 0.5
        warnings.append(f"⚠️ Stochastic %K {stoch['k']:.1f} — overbought territory")

    # ── SMA200 bonus ──
    sma200 = ma.get("sma200_val")
    if sma200 and price > sma200:
        raw += 0.5
        reasons.append(f"✅ Price above 200-day SMA ({sma200:.2f}) — long-term bullish")

    # Clamp to 0-10
    score = max(0.0, min(10.0, raw))
    return round(score, 1), reasons, warnings


# ── Decision engine ───────────────────────────────────────────────────────────

def decision_engine(score: float, ind: dict, price: float) -> tuple[str, float, str]:
    """
    Convert a numeric score into BUY / SELL / HOLD + confidence + one-liner summary.

    Thresholds
    ──────────
      score ≥ 7.0  AND  MACD Bullish  →  BUY
      score ≤ 3.5  AND  MACD Bearish  →  SELL
      else                             →  HOLD

    Confidence = how far score is from the neutral midpoint (5), scaled to %.
    """
    macd_bullish = ind["macd"]["signal"] == "Bullish"
    rsi_val      = ind["rsi"]["value"]

    # Extra safety: never BUY into extreme overbought (RSI > 80)
    if score >= 7.0 and macd_bullish and rsi_val <= 80:
        signal = "BUY"
        summary = (
            "Strong bullish confluence — multiple indicators aligned upward. "
            "Consider entering with defined stop-loss."
        )
    elif score <= 3.5 and not macd_bullish:
        signal = "SELL"
        summary = (
            "Bearish confluence — indicators pointing downward. "
            "Consider exiting or waiting for trend reversal."
        )
    else:
        signal = "HOLD"
        summary = (
            "Mixed signals — no clear edge detected. "
            "Wait for stronger confluence before entering a position."
        )

    # Confidence: distance from neutral (5) mapped to 0-100%
    confidence = abs(score - 5.0) / 5.0 * 100
    confidence = round(max(10.0, min(confidence, 95.0)), 1)

    return signal, confidence, summary


# ── Main analysis function ────────────────────────────────────────────────────

def analyze_stock(ticker: str, period: str = "1y") -> TradeAnalysis:
    """
    Full analysis pipeline for a single stock.
    Returns a TradeAnalysis dataclass ready for display.
    """
    result = fetch_stock_data(ticker, period=period)

    if result["error"]:
        return TradeAnalysis(
            ticker=ticker.upper(),
            company_name=ticker.upper(),
            current_price=0.0,
            change_pct=0.0,
            error=result["error"],
        )

    df    = result["history"]
    quote = result["quote"]

    # Validate we have enough data
    valid, msg = validate_dataframe(df, min_rows=30)
    if not valid:
        return TradeAnalysis(
            ticker=ticker.upper(),
            company_name=quote["name"],
            current_price=quote["current_price"],
            change_pct=quote["change_pct"],
            error=msg,
        )

    price = quote["current_price"]

    # ── Compute indicators ──
    ind = compute_all(df)

    # ── ATR-based risk levels ──
    atr        = calculate_atr(df)
    stop_loss  = calculate_stop_loss(price, atr)
    target     = calculate_target(price, atr)
    rr         = calculate_risk_reward(price, stop_loss, target)

    # ── Score + Decision ──
    score, reasons, warnings_list = score_trade(ind, price, df)
    signal, confidence, summary   = decision_engine(score, ind, price)

    # ── Overall trend label ──
    ma_trend = _classify_ma_trend(price, ind["ma"])
    if ma_trend == "Bullish" and ind["macd"]["signal"] == "Bullish":
        trend = "Bullish 📈"
    elif ma_trend == "Bearish" and ind["macd"]["signal"] == "Bearish":
        trend = "Bearish 📉"
    else:
        trend = "Neutral / Consolidating ↔"

    # Prepend the one-liner summary to explanations
    explanation = [f"💡 {summary}"] + reasons

    return TradeAnalysis(
        ticker          = ticker.upper(),
        company_name    = quote["name"],
        current_price   = price,
        change_pct      = quote["change_pct"],
        rsi             = ind["rsi"]["value"],
        rsi_signal      = ind["rsi"]["signal"],
        macd_signal     = ind["macd"]["signal"],
        macd_crossover  = ind["macd"]["crossover"],
        ma_trend        = ma_trend,
        vwap_signal     = ind["vwap"]["signal"],
        bb_signal       = _classify_bb(price, ind["bb"]),
        stoch_signal    = ind["stoch"]["signal"],
        volume_ratio    = volume_ratio(df),
        volume_spike    = is_volume_spike(df),
        trend           = trend,
        score           = score,
        confidence      = confidence,
        signal          = signal,
        explanation     = explanation,
        warnings        = warnings_list,
        atr             = round(atr, 2),
        stop_loss       = stop_loss,
        target          = target,
        risk_reward     = rr,
        indicators      = ind,
        error           = "",
    )


# ── Multi-stock comparison ────────────────────────────────────────────────────

def compare_stocks(tickers: list[str], period: str = "1y") -> list[TradeAnalysis]:
    """
    Analyse multiple tickers and return sorted by score (best first).
    """
    analyses = []
    for t in tickers:
        t = t.strip().upper()
        if t:
            analyses.append(analyze_stock(t, period))

    # Sort: errors last, then by score descending
    analyses.sort(key=lambda a: (-a.score if not a.error else -999))
    return analyses


# ── Simple MA-crossover back-tester ──────────────────────────────────────────

def run_backtest(ticker: str, fast_ma: int = 50, slow_ma: int = 200, period: str = "2y") -> dict:
    """
    Back-test a Golden Cross / Death Cross (MA crossover) strategy.

    Logic
    ─────
      BUY  when fast MA crosses above slow MA
      SELL when fast MA crosses below slow MA

    Returns a dict with:
        total_trades, wins, losses, win_rate, total_return_pct,
        trades (list of dicts), benchmark_return_pct, equity_curve (Series)
    """
    try:
        df = fetch_for_backtest(ticker, period=period)
    except ValueError as exc:
        return {"error": str(exc)}

    if len(df) < slow_ma + 10:
        return {"error": f"Not enough data for {slow_ma}-day MA. Try a longer period."}

    close   = df["Close"]
    fast    = close.rolling(fast_ma).mean()
    slow_   = close.rolling(slow_ma).mean()

    position  = 0       # 0 = flat, 1 = long
    entry_px  = 0.0
    trades    = []
    equity    = [1.0]   # normalised equity curve starting at 1

    for i in range(slow_ma, len(df)):
        f_prev, f_curr = float(fast.iloc[i - 1]), float(fast.iloc[i])
        s_prev, s_curr = float(slow_.iloc[i - 1]), float(slow_.iloc[i])
        px             = float(close.iloc[i])
        date           = df.index[i]

        # Golden cross → BUY
        if f_prev < s_prev and f_curr > s_curr and position == 0:
            position = 1
            entry_px = px
            trades.append({"type": "BUY", "date": date, "price": px, "pnl_pct": None})

        # Death cross → SELL
        elif f_prev > s_prev and f_curr < s_curr and position == 1:
            pnl_pct  = (px - entry_px) / entry_px * 100
            position = 0
            trades[-1]["exit_date"]  = date
            trades[-1]["exit_price"] = px
            trades[-1]["pnl_pct"]    = round(pnl_pct, 2)
            trades.append({"type": "SELL", "date": date, "price": px, "pnl_pct": None})

        # Track equity (if in position, mark to market)
        if position == 1 and entry_px > 0:
            equity.append(equity[-1] * (px / float(close.iloc[i - 1])))
        else:
            equity.append(equity[-1])

    # Close open position at last price
    if position == 1:
        px       = float(close.iloc[-1])
        pnl_pct  = (px - entry_px) / entry_px * 100
        trades[-1]["exit_date"]  = df.index[-1]
        trades[-1]["exit_price"] = px
        trades[-1]["pnl_pct"]    = round(pnl_pct, 2)

    # Stats
    completed = [t for t in trades if t.get("pnl_pct") is not None and t["type"] == "BUY"]
    wins       = [t for t in completed if t["pnl_pct"] > 0]
    losses     = [t for t in completed if t["pnl_pct"] <= 0]
    total_ret  = round((equity[-1] - 1) * 100, 2)
    bm_ret     = round((float(close.iloc[-1]) / float(close.iloc[slow_ma]) - 1) * 100, 2)

    equity_series = pd.Series(equity, index=df.index[slow_ma - 1 :])

    return {
        "total_trades":       len(completed),
        "wins":               len(wins),
        "losses":             len(losses),
        "win_rate":           round(len(wins) / len(completed) * 100, 1) if completed else 0,
        "total_return_pct":   total_ret,
        "benchmark_return_pct": bm_ret,
        "trades":             completed,
        "equity_curve":       equity_series,
        "error":              "",
    }
