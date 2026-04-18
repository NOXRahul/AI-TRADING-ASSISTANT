# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Trading Decision Assistant — Streamlit UI
# Run:  streamlit run app.py
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analyzer import analyze_stock, compare_stocks, run_backtest, TradeAnalysis
from utils   import signal_color, score_color, format_currency, format_percent, format_number

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title  = "AI Trading Assistant",
    page_icon   = "📈",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* ── Global ── */
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

    /* ── Metric cards ── */
    div[data-testid="metric-container"] {
        background: #1E1E2E;
        border: 1px solid #313244;
        border-radius: 12px;
        padding: 14px 18px;
    }

    /* ── Signal badge ── */
    .signal-badge {
        display: inline-block;
        padding: 6px 22px;
        border-radius: 30px;
        font-size: 1.4rem;
        font-weight: 800;
        letter-spacing: 2px;
    }

    /* ── Score ring ── */
    .score-ring {
        font-size: 3.5rem;
        font-weight: 900;
        text-align: center;
        line-height: 1.1;
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
        border-bottom: 2px solid #313244;
        padding-bottom: 4px;
        margin-bottom: 12px;
        color: #CDD6F4;
    }

    /* ── Warning box ── */
    .warn-box {
        background: #2A1F1F;
        border-left: 4px solid #D50000;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 6px;
    }

    /* ── Reason box ── */
    .reason-box {
        background: #1A2A1F;
        border-left: 4px solid #00C853;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    # Inline SVG logo — works fully offline, no external URL needed
    st.markdown(
        """
        <svg width="72" height="72" viewBox="0 0 72 72" xmlns="http://www.w3.org/2000/svg">
          <rect width="72" height="72" rx="16" fill="#1E3A5F"/>
          <rect x="10" y="42" width="10" height="18" rx="2" fill="#4FC3F7"/>
          <rect x="24" y="30" width="10" height="30" rx="2" fill="#4FC3F7"/>
          <rect x="38" y="20" width="10" height="40" rx="2" fill="#00C853"/>
          <rect x="52" y="10" width="10" height="50" rx="2" fill="#00C853"/>
          <polyline points="15,44 29,32 43,22 57,12"
                    fill="none" stroke="#FFD700" stroke-width="2.5"
                    stroke-linecap="round" stroke-linejoin="round"/>
          <polygon points="57,8 63,14 51,14" fill="#FFD700"/>
        </svg>
        """,
        unsafe_allow_html=True,
    )
    st.title("AI Trading Assistant")
    st.caption("Powered by yfinance · Built with ❤️")
    st.divider()

    mode = st.radio(
        "Mode",
        ["Single Stock", "Multi-Stock Compare", "Backtester"],
        index=0,
    )
    st.divider()

    period = st.selectbox(
        "Analysis Period",
        ["6mo", "1y", "2y", "5y"],
        index=1,
        help="How much historical data to load",
    )

    st.divider()
    st.markdown("**Quick Examples**")
    st.code("RELIANCE.NS\nTCS.NS\nINFY.NS\nAAPL\nMSFT\nTSLA")
    st.divider()
    st.caption("⚠️ For educational purposes only. Not financial advice.")


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Chart builder
# ─────────────────────────────────────────────────────────────────────────────

def build_price_chart(analysis: TradeAnalysis, df: pd.DataFrame) -> go.Figure:
    """Build an interactive Plotly chart: candlestick + MAs + volume + RSI + MACD."""

    ind = analysis.indicators
    ma  = ind["ma"]

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.55, 0.20, 0.25],
        subplot_titles=["Price & Moving Averages", "Volume", "RSI"],
    )

    # ── Candlestick ──
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
            name="OHLC",
            increasing_line_color="#00C853",
            decreasing_line_color="#D50000",
        ),
        row=1, col=1,
    )

    colours = {
        "sma20":  "#FFD700",
        "sma50":  "#00BFFF",
        "sma200": "#FF69B4",
        "ema9":   "#7FFF00",
        "ema21":  "#FF8C00",
    }

    for key, colour in colours.items():
        series = ma.get(key)
        if series is not None and not series.dropna().empty:
            fig.add_trace(
                go.Scatter(
                    x=series.index, y=series,
                    name=key.upper().replace("_", "-"),
                    line=dict(color=colour, width=1.5),
                    opacity=0.85,
                ),
                row=1, col=1,
            )

    # ── VWAP ──
    vwap_series = ind["vwap"]["series"]
    fig.add_trace(
        go.Scatter(
            x=vwap_series.index, y=vwap_series,
            name="VWAP",
            line=dict(color="#DA70D6", width=1.5, dash="dot"),
        ),
        row=1, col=1,
    )

    # ── Bollinger Bands ──
    bb = ind["bb"]
    for key, colour, dash, name in [
        ("upper_series",  "#4FC3F7", "dot",  "BB Upper"),
        ("middle_series", "#B0BEC5", "dash", "BB Middle"),
        ("lower_series",  "#4FC3F7", "dot",  "BB Lower"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=bb[key].index, y=bb[key],
                name=name,
                line=dict(color=colour, width=1, dash=dash),
                opacity=0.6,
            ),
            row=1, col=1,
        )

    # ── Volume ──
    vol_colors = [
        "#00C853" if c >= o else "#D50000"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume",
               marker_color=vol_colors, opacity=0.7),
        row=2, col=1,
    )

    # ── RSI ──
    rsi_series = ind["rsi"]["series"]
    fig.add_trace(
        go.Scatter(
            x=rsi_series.index, y=rsi_series,
            name="RSI", line=dict(color="#9C27B0", width=2),
        ),
        row=3, col=1,
    )
    for level, colour in [(70, "rgba(213,0,0,0.25)"), (30, "rgba(0,200,83,0.25)")]:
        fig.add_hline(
            y=level, line_dash="dash",
            line_color=colour,
            row=3, col=1,
        )

    # ── Layout ──
    fig.update_layout(
        height=650,
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, font_size=11),
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="x unified",
    )
    fig.update_yaxes(gridcolor="#1E1E2E")
    fig.update_xaxes(gridcolor="#1E1E2E")

    return fig


def build_macd_chart(analysis: TradeAnalysis) -> go.Figure:
    """Separate MACD chart."""
    ind  = analysis.indicators["macd"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ind["macd_series"].index, y=ind["macd_series"],
        name="MACD", line=dict(color="#2979FF", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=ind["signal_series"].index, y=ind["signal_series"],
        name="Signal", line=dict(color="#FF6D00", width=2),
    ))

    hist = ind["hist_series"]
    colours = ["#00C853" if v >= 0 else "#D50000" for v in hist]
    fig.add_trace(go.Bar(x=hist.index, y=hist, name="Histogram", marker_color=colours, opacity=0.7))

    fig.update_layout(
        title="MACD",
        height=280,
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
    )
    fig.update_yaxes(gridcolor="#1E1E2E")
    fig.update_xaxes(gridcolor="#1E1E2E")
    return fig


def build_equity_chart(equity: pd.Series, benchmark: float) -> go.Figure:
    """Back-test equity curve chart."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity.index, y=(equity - 1) * 100,
        name="Strategy Return %",
        fill="tozeroy",
        line=dict(color="#00C853", width=2),
    ))
    fig.add_hline(y=benchmark, line_dash="dash", line_color="#FF6D00",
                  annotation_text=f"Buy & Hold {benchmark:.1f}%")
    fig.update_layout(
        title="Equity Curve vs Buy & Hold",
        height=300,
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Render a single analysis card
# ─────────────────────────────────────────────────────────────────────────────

def render_analysis(analysis: TradeAnalysis, df: pd.DataFrame | None = None):
    """Render full analysis results for one stock."""

    if analysis.error:
        st.error(f"❌ {analysis.ticker}: {analysis.error}")
        return

    sc  = signal_color(analysis.signal)
    skc = score_color(analysis.score)

    # ── Title row ──
    col_title, col_badge = st.columns([3, 1])
    with col_title:
        change_arrow = "▲" if analysis.change_pct >= 0 else "▼"
        change_col   = "#00C853" if analysis.change_pct >= 0 else "#D50000"
        st.markdown(
            f"### {analysis.ticker} &nbsp; <span style='font-size:0.85rem;color:#9E9E9E'>"
            f"{analysis.company_name}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<span style='font-size:2rem;font-weight:700'>{format_currency(analysis.current_price)}</span>"
            f" &nbsp; <span style='color:{change_col}'>{change_arrow} "
            f"{format_percent(analysis.change_pct)}</span>",
            unsafe_allow_html=True,
        )
    with col_badge:
        st.markdown(
            f"<div style='text-align:center;margin-top:12px'>"
            f"<span class='signal-badge' style='background:{sc};color:#fff'>"
            f"{analysis.signal}</span><br>"
            f"<span style='font-size:0.8rem;color:#9E9E9E'>Confidence: "
            f"{analysis.confidence:.0f}%</span></div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Score + Indicators ──
    col_score, col_ind1, col_ind2, col_ind3 = st.columns([1, 1, 1, 1])

    with col_score:
        st.markdown(
            f"<div class='score-ring' style='color:{skc}'>{analysis.score}/10</div>"
            f"<div style='text-align:center;color:#9E9E9E;font-size:0.85rem'>Trade Score</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='text-align:center;margin-top:8px;font-size:0.95rem'>"
            f"<b>Trend:</b> {analysis.trend}</div>",
            unsafe_allow_html=True,
        )

    rsi_col = "#00C853" if analysis.rsi_signal == "Oversold" else \
              "#D50000" if analysis.rsi_signal == "Overbought" else "#FF6D00"
    with col_ind1:
        st.metric("RSI (14)", f"{analysis.rsi:.1f}", analysis.rsi_signal)
        st.metric("Stochastic", analysis.stoch_signal)

    macd_col = "#00C853" if analysis.macd_signal == "Bullish" else "#D50000"
    with col_ind2:
        xover = " ⚡ Crossover" if analysis.macd_crossover else ""
        st.metric("MACD", analysis.macd_signal + xover)
        st.metric("MA Trend", analysis.ma_trend)

    vwap_col = "#00C853" if "Above" in analysis.vwap_signal else "#D50000"
    with col_ind3:
        st.metric("VWAP", analysis.vwap_signal)
        spike = "Yes 🔥" if analysis.volume_spike else "No"
        st.metric("Volume Spike", spike, f"{analysis.volume_ratio:.1f}× avg")

    st.divider()

    # ── Risk / Reward ──
    col_r1, col_r2, col_r3, col_r4 = st.columns(4)
    col_r1.metric("ATR (14)", format_currency(analysis.atr))
    col_r2.metric("Stop Loss", format_currency(analysis.stop_loss),
                  f"-{analysis.risk_reward.get('risk_pct',0):.1f}%")
    col_r3.metric("Target", format_currency(analysis.target),
                  f"+{analysis.risk_reward.get('reward_pct',0):.1f}%")
    rr_ratio = analysis.risk_reward.get("rr_ratio", 0)
    viable   = "✅ Viable" if analysis.risk_reward.get("viable") else "⚠️ Tight"
    col_r4.metric("Risk/Reward", f"1 : {rr_ratio:.1f}", viable)

    st.divider()

    # ── Explanation + Warnings ──
    col_exp, col_warn = st.columns([3, 2])
    with col_exp:
        st.markdown("<div class='section-header'>📋 Analysis Reasons</div>", unsafe_allow_html=True)
        for reason in analysis.explanation:
            st.markdown(
                f"<div class='reason-box'>{reason}</div>",
                unsafe_allow_html=True,
            )

    with col_warn:
        st.markdown("<div class='section-header'>⚠️ Risk Warnings</div>", unsafe_allow_html=True)
        if analysis.warnings:
            for w in analysis.warnings:
                st.markdown(f"<div class='warn-box'>{w}</div>", unsafe_allow_html=True)
        else:
            st.success("No major risk warnings at this time.")

    # ── Chart ──
    if df is not None and not df.empty:
        st.divider()
        st.markdown("<div class='section-header'>📊 Price Chart</div>", unsafe_allow_html=True)
        st.plotly_chart(build_price_chart(analysis, df), use_container_width=True)

        st.plotly_chart(build_macd_chart(analysis), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# MODE 1 — Single Stock
# ─────────────────────────────────────────────────────────────────────────────

if mode == "Single Stock":
    st.title("📈 AI Trading Assistant")
    st.caption("Enter a stock ticker to get a full AI-powered trade analysis.")

    ticker_input = st.text_input(
        "Stock Ticker",
        placeholder="e.g. RELIANCE.NS, TCS.NS, AAPL, TSLA ...",
        label_visibility="collapsed",
    ).strip().upper()

    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        analyse_btn = st.button("🔍 Analyse", type="primary", use_container_width=True)

    if analyse_btn and ticker_input:
        with st.spinner(f"Fetching data and analysing {ticker_input} ..."):
            analysis = analyze_stock(ticker_input, period=period)

        if not analysis.error:
            # Also get the raw df for charting
            from data_fetcher import fetch_historical
            try:
                df = fetch_historical(ticker_input, period=period)
            except Exception:
                df = None

            render_analysis(analysis, df)
        else:
            st.error(f"❌ {analysis.error}")

    elif analyse_btn:
        st.warning("Please enter a ticker symbol first.")

    if not ticker_input:
        st.info("💡 Tip: For Indian stocks add `.NS` suffix — e.g. `RELIANCE.NS`, `TCS.NS`. "
                "US stocks use plain ticker — e.g. `AAPL`, `MSFT`.")


# ─────────────────────────────────────────────────────────────────────────────
# MODE 2 — Multi-Stock Compare
# ─────────────────────────────────────────────────────────────────────────────

elif mode == "Multi-Stock Compare":
    st.title("📊 Multi-Stock Comparison")
    st.caption("Compare multiple stocks side-by-side. Best opportunity highlighted.")

    default_tickers = "RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, WIPRO.NS"
    tickers_raw = st.text_area(
        "Enter tickers (comma-separated)",
        value=default_tickers,
        height=80,
    )

    if st.button("🔍 Compare All", type="primary"):
        tickers = [t.strip() for t in tickers_raw.split(",") if t.strip()]
        if not tickers:
            st.warning("Add at least one ticker.")
        else:
            with st.spinner(f"Analysing {len(tickers)} stocks ..."):
                results = compare_stocks(tickers, period=period)

            # ── Summary table ──
            st.subheader("📋 Comparison Table")
            rows = []
            for a in results:
                rows.append({
                    "Ticker":    a.ticker,
                    "Name":      a.company_name[:25],
                    "Price":     format_currency(a.current_price),
                    "Chg %":     format_percent(a.change_pct),
                    "Signal":    a.signal,
                    "Score":     a.score,
                    "RSI":       a.rsi,
                    "MACD":      a.macd_signal,
                    "Trend":     a.ma_trend,
                    "Confidence":f"{a.confidence:.0f}%",
                    "Error":     a.error or "—",
                })

            cmp_df = pd.DataFrame(rows)

            def colour_signal(val):
                if val == "BUY":  return "background-color:#003300;color:#00C853"
                if val == "SELL": return "background-color:#330000;color:#D50000"
                return "background-color:#332200;color:#FF6D00"

            def colour_score(val):
                if isinstance(val, float):
                    if val >= 7:   return "color:#00C853;font-weight:700"
                    if val <= 3.5: return "color:#D50000;font-weight:700"
                return "color:#FF6D00"

            styled = (
                cmp_df.style
                .applymap(colour_signal, subset=["Signal"])
                .applymap(colour_score,  subset=["Score"])
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)

            # ── Best pick highlight ──
            best = next((a for a in results if not a.error), None)
            if best:
                st.success(f"⭐ Best Opportunity: **{best.ticker}** — Score {best.score}/10, Signal: **{best.signal}**")

            # ── Expandable detail for each stock ──
            st.divider()
            st.subheader("🔎 Detailed Analysis")
            for a in results:
                with st.expander(f"{a.ticker} — {a.signal}  (Score: {a.score}/10)", expanded=False):
                    if a.error:
                        st.error(a.error)
                    else:
                        from data_fetcher import fetch_historical
                        try:
                            df = fetch_historical(a.ticker, period=period)
                        except Exception:
                            df = None
                        render_analysis(a, df)


# ─────────────────────────────────────────────────────────────────────────────
# MODE 3 — Backtester
# ─────────────────────────────────────────────────────────────────────────────

elif mode == "Backtester":
    st.title("⏱️ MA Crossover Backtester")
    st.caption(
        "Tests a Golden Cross / Death Cross strategy: "
        "**BUY** when fast MA crosses above slow MA, **SELL** when it crosses below."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        bt_ticker = st.text_input("Ticker", value="AAPL").strip().upper()
    with col2:
        fast_ma = st.selectbox("Fast MA", [10, 20, 50], index=1)
    with col3:
        slow_ma = st.selectbox("Slow MA", [50, 100, 200], index=2)

    bt_period = st.selectbox("Backtest Period", ["1y", "2y", "3y", "5y"], index=2)

    if st.button("▶️ Run Backtest", type="primary"):
        with st.spinner("Running backtest …"):
            bt = run_backtest(bt_ticker, fast_ma=fast_ma, slow_ma=slow_ma, period=bt_period)

        if bt.get("error"):
            st.error(bt["error"])
        else:
            # ── Stats ──
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Trades",  bt["total_trades"])
            c2.metric("Win Rate",      f"{bt['win_rate']:.1f}%")
            c3.metric("Strategy Ret.", format_percent(bt["total_return_pct"]))
            c4.metric("Buy & Hold",    format_percent(bt["benchmark_return_pct"]))
            alpha = bt["total_return_pct"] - bt["benchmark_return_pct"]
            c5.metric("Alpha",         format_percent(alpha),
                      "Outperform" if alpha > 0 else "Underperform")

            # ── Equity curve ──
            eq = bt["equity_curve"]
            st.plotly_chart(
                build_equity_chart(eq, bt["benchmark_return_pct"]),
                use_container_width=True,
            )

            # ── Trade log ──
            if bt["trades"]:
                st.subheader("📋 Trade Log")
                trade_rows = []
                for t in bt["trades"]:
                    trade_rows.append({
                        "Entry Date":  str(t["date"])[:10],
                        "Entry Price": format_currency(t["price"]),
                        "Exit Date":   str(t.get("exit_date", "Open"))[:10],
                        "Exit Price":  format_currency(t.get("exit_price", 0)),
                        "P&L %":       format_percent(t.get("pnl_pct", 0)),
                        "Result":      "✅ Win" if (t.get("pnl_pct") or 0) > 0 else "❌ Loss",
                    })
                trade_df = pd.DataFrame(trade_rows)

                def colour_result(val):
                    if "Win" in str(val):  return "color:#00C853"
                    if "Loss" in str(val): return "color:#D50000"
                    return ""

                st.dataframe(
                    trade_df.style.applymap(colour_result, subset=["Result"]),
                    use_container_width=True,
                    hide_index=True,
                )

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.divider()
st.markdown(
    "<div style='text-align:center;color:#555;font-size:0.8rem'>"
    "AI Trading Assistant &nbsp;·&nbsp; Data: Yahoo Finance &nbsp;·&nbsp; "
    "⚠️ Educational use only — not financial advice"
    "</div>",
    unsafe_allow_html=True,
)
