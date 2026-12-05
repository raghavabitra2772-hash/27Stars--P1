"""Interactive Streamlit dashboard for the Index-Constituent Divergence & Correlation Indicator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analyzer import (
    BEHAVIOR_ORDER,
    CORR_REGIME_ORDER,
    HORIZONS,
    AnalysisConfig,
    build_event_panel,
    compute_indicator_series,
    run_monthly_contrarian_strategy,
    scan_current_opportunities,
    summarize_by_groups,
)
from src.constituents import INDICES, fetch_index_and_constituents

st.set_page_config(
    page_title="Index-Constituent Divergence & Correlation Indicator",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Index-Constituent Divergence & Correlation Indicator")
st.caption(
    "Analyze how constituent stocks behave when an index surges or drops—and whether "
    "**inverse correlation** or **high positive correlation** creates forward opportunities "
    "across 1W, 2W, 4W, 2M, 3M, and 6M horizons."
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Indicator Settings")

    index_key = st.selectbox(
        "Target Index",
        options=list(INDICES.keys()),
        format_func=lambda k: f"{INDICES[k].name} ({INDICES[k].index_ticker})",
    )
    period = st.selectbox(
        "Historical Lookback",
        options=["2y", "5y", "10y", "max"],
        index=1,
    )

    st.subheader("Event Trigger (Index Move)")
    event_window = st.slider(
        "Event Window (Trading Days)",
        min_value=1,
        max_value=21,
        value=5,
        help="Window over which the index & constituent % move is measured (5 = ~1 week).",
    )
    idx_thresh_pct = st.slider(
        "Index Move Threshold (±%)",
        min_value=0.5,
        max_value=8.0,
        value=2.0,
        step=0.25,
        help="Minimum index % gain or loss over the event window to trigger an event.",
    )
    cooldown_days = st.slider(
        "Event Cooldown (Trading Days)",
        min_value=1,
        max_value=21,
        value=5,
        help="Minimum spacing between consecutive events to avoid overlapping-window double counting.",
    )

    st.subheader("Constituent & Correlation Regimes")
    consol_band_pct = st.slider(
        "Consolidation Band (±%)",
        min_value=0.1,
        max_value=3.0,
        value=0.5,
        step=0.1,
        help="Stocks within [-band, +band] are classified as 'Consolidated'.",
    )
    corr_window = st.slider(
        "Rolling Correlation Window (Days)",
        min_value=10,
        max_value=90,
        value=20,
        step=5,
    )
    inv_corr_thresh = st.slider(
        "Inverse Correlation Threshold (ρ <)",
        min_value=-0.5,
        max_value=0.2,
        value=-0.10,
        step=0.05,
    )
    high_corr_thresh = st.slider(
        "High Positive Correlation Threshold (ρ >)",
        min_value=0.3,
        max_value=0.9,
        value=0.60,
        step=0.05,
    )

    force_refresh = st.button("🔄 Refresh Market Data")

config = AnalysisConfig(
    event_window=event_window,
    index_up_threshold=idx_thresh_pct / 100.0,
    index_down_threshold=-idx_thresh_pct / 100.0,
    stock_consolidation_band=consol_band_pct / 100.0,
    corr_window=corr_window,
    inverse_corr_threshold=inv_corr_thresh,
    high_corr_threshold=high_corr_thresh,
    cooldown_days=cooldown_days,
)


@st.cache_data(ttl=3600, show_spinner="Fetching index & constituent prices from Yahoo Finance...")
def load_market_data(idx_key: str, lookback: str, refresh_token: bool):
    return fetch_index_and_constituents(
        idx_key, period=lookback, use_cache=not refresh_token
    )


index_close, const_df, dropped_tickers = load_market_data(index_key, period, force_refresh)

if dropped_tickers:
    st.sidebar.info(
        f"Skipped {len(dropped_tickers)} ticker(s) with insufficient history: "
        + ", ".join(dropped_tickers[:5])
        + ("..." if len(dropped_tickers) > 5 else "")
    )

events_df = build_event_panel(index_close, const_df, config)
indicator_df = compute_indicator_series(index_close, const_df, config)
latest_info, scan_df = scan_current_opportunities(index_close, const_df, events_df, config)

n_up_events = (
    events_df[events_df["index_direction"] == "Index Up"]["date"].nunique()
    if not events_df.empty
    else 0
)
n_down_events = (
    events_df[events_df["index_direction"] == "Index Down"]["date"].nunique()
    if not events_df.empty
    else 0
)

# Top KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    f"{INDICES[index_key].name}",
    f"{latest_info['index_close']:,.2f}",
    f"{latest_info['index_event_ret'] * 100:+.2f}% ({event_window}D)",
)
k2.metric("Constituents Analyzed", f"{const_df.shape[1]}")
k3.metric("Index Up Events", f"{n_up_events}", f"≥ +{idx_thresh_pct:.2f}%")
k4.metric("Index Down Events", f"{n_down_events}", f"≤ -{idx_thresh_pct:.2f}%")
latest_avg_corr = indicator_df["avg_rolling_corr"].iloc[-1]
k5.metric("Avg Stock-Index Corr", f"{latest_avg_corr:.2f}" if pd.notna(latest_avg_corr) else "N/A")

if events_df.empty:
    st.warning(
        "No index events matched the current threshold. Try lowering the **Index Move Threshold (±%)** "
        "or increasing the **Event Window** in the sidebar."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_monthly, tab_live, tab_behavior, tab_corr, tab_stock = st.tabs(
    [
        "📅 Monthly Contrarian Strategy",
        "📡 Live Indicator & Scanner",
        "📊 Index Up vs. Down Behavior",
        "🔀 Inverse vs. Positive Correlation Edge",
        "🔍 Individual Stock Deep-Dive",
    ]
)

# === TAB 0: Monthly Contrarian Strategy ===
with tab_monthly:
    st.subheader("Monthly Strategy: Buy Fallen Constituents When Index Was Up")
    st.caption(
        "Rule: At the start of each month, if the index closed **up** in the previous month, "
        "buy an equal-weight basket of constituent stocks that **fell down** in that same month."
    )

    m_c1, m_c2, m_c3, m_c4, m_c5 = st.columns(5)
    idx_filter_mode = m_c1.selectbox(
        "Index Condition",
        options=["Every Month (No Index Filter)", "Only When Index Was Up", "Only When Index Was Down"],
        index=1,
    )
    min_idx_up_pct = m_c2.number_input(
        "Min Index Gain (%) [if Up]", min_value=0.0, max_value=10.0, value=0.0, step=0.5
    )
    top_n_mode = m_c3.selectbox(
        "Stock Selection",
        options=["Bottom 3 worst", "Bottom 5 worst", "Bottom 10 worst", "All fallen (< 0%)"],
        index=1,
    )
    hold_mode_label = m_c4.selectbox(
        "Hold Duration",
        options=["Full Month", "2 Weeks (10 Trading Days)", "1 Week (5 Trading Days)"],
    )
    idle_mode_label = m_c5.selectbox(
        "When No Trade",
        options=["Hold Cash (0%)", "Hold Index (Benchmark)"],
    )

    if idx_filter_mode == "Every Month (No Index Filter)":
        min_idx_val = -1.0
    elif idx_filter_mode == "Only When Index Was Up":
        min_idx_val = min_idx_up_pct / 100.0
    else:
        min_idx_val = -1.0  # handled via max_stock_ret below if needed

    if top_n_mode == "All fallen (< 0%)":
        top_n_val = None
        max_stk_val = 0.0
    else:
        top_n_val = int(top_n_mode.split()[1])
        max_stk_val = 1.0 if idx_filter_mode == "Every Month (No Index Filter)" else 0.0

    hold_days_val = 10 if "2 Weeks" in hold_mode_label else (5 if "1 Week" in hold_mode_label else None)
    idle_val = "cash" if "Cash" in idle_mode_label else "index"

    strat_res = run_monthly_contrarian_strategy(
        index_close,
        const_df,
        min_index_up=min_idx_val,
        max_stock_ret=max_stk_val,
        top_n_worst=top_n_val,
        idle_mode=idle_val,
        hold_days=hold_days_val,
    )

    sm = strat_res["strategy_metrics"]
    bm = strat_res["benchmark_metrics"]
    m_df = strat_res["monthly_df"]
    h_sum = strat_res["horizon_summary"]

    sk1, sk2, sk3, sk4, sk5, sk6 = st.columns(6)
    sk1.metric("Strategy CAGR", f"{sm['cagr']*100:.2f}%", f"vs Index {bm['cagr']*100:.2f}%")
    sk2.metric("Total Return", f"{sm['total_return']*100:.1f}%", f"vs Index {bm['total_return']*100:.1f}%")
    sk3.metric("Sharpe Ratio", f"{sm['sharpe']:.2f}", f"vs Index {bm['sharpe']:.2f}")
    sk4.metric("Max Drawdown", f"{sm['max_drawdown']*100:.1f}%", f"Index {bm['max_drawdown']*100:.1f}%")
    sk5.metric("Winning Months", f"{sm['win_months_pct']*100:.1f}%")
    active_months = int(m_df["active_trade"].sum()) if not m_df.empty else 0
    sk6.metric("Active Months", f"{active_months} / {len(m_df)}")

    if not m_df.empty:
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=m_df["exit_date"],
                y=m_df["strategy_equity"] * 100,
                name="Monthly Contrarian Strategy (100 = Start)",
                line=dict(color="#00c853", width=2.5),
            )
        )
        fig_eq.add_trace(
            go.Scatter(
                x=m_df["exit_date"],
                y=m_df["benchmark_equity"] * 100,
                name=f"{INDICES[index_key].name} Buy & Hold",
                line=dict(color="#1f77b4", width=2, dash="dot"),
            )
        )
        fig_eq.update_layout(
            title="Portfolio Equity Curve (Rebalanced Monthly, Base = 100)",
            yaxis_title="Portfolio Value",
            height=420,
            hovermode="x unified",
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    if not h_sum.empty:
        st.markdown("#### Forward Performance of Bought Stocks Across 1W – 6M Horizons")
        hc1, hc2 = st.columns(2)
        h_plot = h_sum.copy()
        h_plot["Mean Ret (%)"] = (h_plot["mean_ret"] * 100).round(2)
        h_plot["Alpha vs Index (%)"] = (h_plot["mean_alpha"] * 100).round(2)
        h_plot["Win Rate (%)"] = (h_plot["win_rate"] * 100).round(1)

        fig_hr = px.bar(
            h_plot,
            x="horizon",
            y=["Mean Ret (%)", "Alpha vs Index (%)"],
            barmode="group",
            title="Average Return & Alpha After Buying Fallen Stocks",
        )
        fig_hr.update_layout(height=360)
        hc1.plotly_chart(fig_hr, use_container_width=True)

        hc2.dataframe(
            h_plot[["horizon", "n", "Mean Ret (%)", "Alpha vs Index (%)", "Win Rate (%)"]],
            use_container_width=True,
            hide_index=True,
        )

    if not m_df.empty:
        st.markdown("#### Month-by-Month Trade Log")
        log_tbl = pd.DataFrame(
            {
                "Entry (Month Start)": m_df["entry_date"].dt.strftime("%Y-%m-%d"),
                "Exit (Month End)": m_df["exit_date"].dt.strftime("%Y-%m-%d"),
                "Prior Mo Index": (m_df["prev_month_index_ret"] * 100).map(lambda x: f"{x:+.2f}%"),
                "Active": m_df["active_trade"],
                "# Stocks": m_df["n_stocks"],
                "Stocks Bought": m_df["tickers"],
                "Strategy Ret": (m_df["strategy_ret"] * 100).map(lambda x: f"{x:+.2f}%"),
                "Index Ret": (m_df["benchmark_ret"] * 100).map(lambda x: f"{x:+.2f}%"),
                "Excess": (m_df["excess_ret"] * 100).map(lambda x: f"{x:+.2f}%"),
            }
        )
        st.dataframe(log_tbl.iloc[::-1], use_container_width=True, hide_index=True)

# === TAB 1: Live Indicator & Scanner ===
with tab_live:
    st.subheader("Index Price + Constituent Behavior & Correlation Indicator")

    fig_ind = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.48, 0.28, 0.24],
        subplot_titles=(
            f"{INDICES[index_key].name} Price & Triggered Events",
            f"Constituent Participation ({event_window}D Window: % Up vs. % Down vs. % Consolidated)",
            f"Rolling {corr_window}D Stock-Index Correlation & Inverse %",
        ),
    )

    fig_ind.add_trace(
        go.Scatter(
            x=indicator_df.index,
            y=indicator_df["index_close"],
            name=INDICES[index_key].name,
            line=dict(color="#1f77b4", width=2),
        ),
        row=1,
        col=1,
    )

    # Mark Index Up / Down events on price chart
    up_dates = events_df[events_df["index_direction"] == "Index Up"]["date"].unique()
    down_dates = events_df[events_df["index_direction"] == "Index Down"]["date"].unique()
    fig_ind.add_trace(
        go.Scatter(
            x=up_dates,
            y=indicator_df.loc[up_dates, "index_close"],
            mode="markers",
            name="Index Up Event",
            marker=dict(symbol="triangle-up", size=9, color="#00c853"),
        ),
        row=1,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(
            x=down_dates,
            y=indicator_df.loc[down_dates, "index_close"],
            mode="markers",
            name="Index Down Event",
            marker=dict(symbol="triangle-down", size=9, color="#ff1744"),
        ),
        row=1,
        col=1,
    )

    # Panel 2: Constituent participation stacked / lines
    fig_ind.add_trace(
        go.Scatter(
            x=indicator_df.index,
            y=indicator_df["pct_moved_up"] * 100,
            name="% Moved Up",
            line=dict(color="#00c853", width=1.5),
        ),
        row=2,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(
            x=indicator_df.index,
            y=indicator_df["pct_fell_down"] * 100,
            name="% Fell Down",
            line=dict(color="#ff1744", width=1.5),
        ),
        row=2,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(
            x=indicator_df.index,
            y=indicator_df["pct_consolidated"] * 100,
            name="% Consolidated",
            line=dict(color="#ffa726", width=1.2, dash="dot"),
        ),
        row=2,
        col=1,
    )

    # Panel 3: Avg correlation & % inverse
    fig_ind.add_trace(
        go.Scatter(
            x=indicator_df.index,
            y=indicator_df["avg_rolling_corr"],
            name="Avg Rolling Corr",
            line=dict(color="#7e57c2", width=1.8),
        ),
        row=3,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(
            x=indicator_df.index,
            y=indicator_df["pct_inverse_corr"],
            name="Share Inverse Corr (0-1)",
            line=dict(color="#26a69a", width=1.4, dash="dash"),
        ),
        row=3,
        col=1,
    )

    fig_ind.update_layout(height=720, hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_ind, use_container_width=True)

    # Live Scanner Table
    st.subheader(
        f"🎯 Current Constituent Opportunity Scanner "
        f"(Latest Bar: {latest_info['date'].strftime('%Y-%m-%d')} | "
        f"Reference Regime: {latest_info['reference_regime']})"
    )
    if latest_info["triggered_up"]:
        st.success(
            f"Active **Index Up** trigger ({latest_info['index_event_ret']*100:+.2f}% over {event_window}D)."
        )
    elif latest_info["triggered_down"]:
        st.error(
            f"Active **Index Down** trigger ({latest_info['index_event_ret']*100:+.2f}% over {event_window}D)."
        )
    else:
        st.info(
            f"No extreme trigger on the latest bar ({latest_info['index_event_ret']*100:+.2f}%). "
            f"Showing historical edge conditioned on **{latest_info['reference_regime']}**."
        )

    signal_filter = st.multiselect(
        "Filter by Signal Type",
        options=sorted(scan_df["signal"].unique()),
        default=sorted(scan_df["signal"].unique()),
    )
    display_scan = scan_df[scan_df["signal"].isin(signal_filter)].copy()

    fmt_scan = pd.DataFrame(
        {
            "Ticker": display_scan["ticker"],
            "Price": display_scan["last_price"].map(lambda x: f"{x:,.2f}"),
            f"{event_window}D Ret": (display_scan["stock_event_ret"] * 100).map(lambda x: f"{x:+.2f}%"),
            "Behavior": display_scan["stock_behavior"],
            f"{corr_window}D Corr": display_scan["rolling_corr"].map(lambda x: f"{x:+.2f}"),
            "Corr Regime": display_scan["corr_regime"],
            "Signal": display_scan["signal"],
            "Best Horizon": display_scan["best_horizon"],
            "Hist 1W Ret": (display_scan["hist_mean_1W"] * 100).map(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "-"
            ),
            "Hist 4W Ret": (display_scan["hist_mean_4W"] * 100).map(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "-"
            ),
            "Hist 3M Ret": (display_scan["hist_mean_3M"] * 100).map(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "-"
            ),
            "Hist 6M Ret": (display_scan["hist_mean_6M"] * 100).map(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "-"
            ),
            "Win Rate (4W)": (display_scan["hist_win_4W"] * 100).map(
                lambda x: f"{x:.1f}%" if pd.notna(x) else "-"
            ),
        }
    )
    st.dataframe(fmt_scan, use_container_width=True, hide_index=True)

# === TAB 2: Index Up vs. Down Behavior ===
with tab_behavior:
    st.subheader("How Constituents Perform Later After Index Up vs. Index Down")
    beh_stats = summarize_by_groups(events_df, ["index_direction", "stock_behavior"])
    beh_stats["stock_behavior"] = pd.Categorical(
        beh_stats["stock_behavior"], categories=BEHAVIOR_ORDER, ordered=True
    )
    beh_stats = beh_stats.sort_values(["index_direction", "stock_behavior", "horizon"])

    metric_choice = st.radio(
        "Metric to Display",
        options=["mean_ret", "mean_alpha", "win_rate", "beat_index_rate"],
        format_func=lambda m: {
            "mean_ret": "Mean Forward Return (%)",
            "mean_alpha": "Mean Excess Return vs. Index / Alpha (%)",
            "win_rate": "Win Rate (% Positive Return)",
            "beat_index_rate": "Beat-Index Rate (% Outperforming Index)",
        }[m],
        horizontal=True,
    )

    c1, c2 = st.columns(2)
    for col, direction in zip([c1, c2], ["Index Up", "Index Down"]):
        sub = beh_stats[beh_stats["index_direction"] == direction].copy()
        sub["val_pct"] = sub[metric_choice] * 100.0
        fig_b = px.bar(
            sub,
            x="horizon",
            y="val_pct",
            color="stock_behavior",
            barmode="group",
            title=f"When {direction}: Forward Performance by Stock Behavior",
            labels={"horizon": "Forward Horizon", "val_pct": "%", "stock_behavior": "Stock Behavior"},
            color_discrete_map={
                "Moved Up": "#00c853",
                "Consolidated": "#ffa726",
                "Fell Down": "#ff1744",
            },
        )
        fig_b.update_layout(height=420)
        col.plotly_chart(fig_b, use_container_width=True)

    st.markdown("#### Detailed Statistics Table")
    tbl = beh_stats.copy()
    tbl["Mean Ret (%)"] = (tbl["mean_ret"] * 100).round(2)
    tbl["Median Ret (%)"] = (tbl["median_ret"] * 100).round(2)
    tbl["Alpha vs Idx (%)"] = (tbl["mean_alpha"] * 100).round(2)
    tbl["Win Rate (%)"] = (tbl["win_rate"] * 100).round(1)
    tbl["Beat Idx (%)"] = (tbl["beat_index_rate"] * 100).round(1)
    tbl["p-value"] = tbl["p_value"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "-")
    st.dataframe(
        tbl[
            [
                "index_direction",
                "stock_behavior",
                "horizon",
                "n",
                "Mean Ret (%)",
                "Median Ret (%)",
                "Alpha vs Idx (%)",
                "Win Rate (%)",
                "Beat Idx (%)",
                "p-value",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

# === TAB 3: Correlation Edge ===
with tab_corr:
    st.subheader("Does Inverse Correlation or High Positive Correlation Give Better Opportunities?")
    corr_stats = summarize_by_groups(events_df, ["index_direction", "corr_regime"])
    corr_stats["corr_regime"] = pd.Categorical(
        corr_stats["corr_regime"], categories=CORR_REGIME_ORDER, ordered=True
    )
    corr_stats = corr_stats.sort_values(["index_direction", "corr_regime", "horizon"])

    corr_metric = st.radio(
        "Comparison Metric",
        options=["mean_alpha", "mean_ret", "win_rate", "return_risk_ratio"],
        format_func=lambda m: {
            "mean_alpha": "Mean Alpha vs. Index (%)",
            "mean_ret": "Mean Forward Return (%)",
            "win_rate": "Win Rate (%)",
            "return_risk_ratio": "Return / Risk Ratio (Mean / Std)",
        }[m],
        horizontal=True,
        key="corr_metric_radio",
    )

    c1, c2 = st.columns(2)
    for col, direction in zip([c1, c2], ["Index Up", "Index Down"]):
        sub = corr_stats[corr_stats["index_direction"] == direction].copy()
        sub["val"] = (
            sub[corr_metric] * 100.0
            if corr_metric != "return_risk_ratio"
            else sub[corr_metric]
        )
        fig_c = px.line(
            sub,
            x="horizon",
            y="val",
            color="corr_regime",
            markers=True,
            title=f"{direction}: Forward Performance by Correlation Regime",
            labels={"horizon": "Horizon", "val": "Value", "corr_regime": "Correlation Regime"},
            color_discrete_map={
                "Inverse Corr": "#26a69a",
                "Low / Moderate Corr": "#78909c",
                "High Positive Corr": "#7e57c2",
            },
        )
        fig_c.update_layout(height=420)
        col.plotly_chart(fig_c, use_container_width=True)

    st.markdown("#### Full Interaction Matrix (Index Direction × Stock Behavior × Correlation Regime)")
    inter_stats = summarize_by_groups(
        events_df, ["index_direction", "stock_behavior", "corr_regime"]
    )
    selected_h = st.selectbox("Select Horizon for Heatmap", options=list(HORIZONS.keys()), index=2)
    heat_sub = inter_stats[inter_stats["horizon"] == selected_h].copy()
    if not heat_sub.empty:
        heat_sub["combo"] = heat_sub["index_direction"] + " | " + heat_sub["stock_behavior"]
        piv = heat_sub.pivot(index="combo", columns="corr_regime", values="mean_alpha") * 100.0
        fig_h = px.imshow(
            piv.round(2),
            text_auto=True,
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0.0,
            title=f"Mean Alpha vs. Index (%) at {selected_h} Horizon",
            labels=dict(x="Correlation Regime", y="Event × Stock Behavior", color="Alpha (%)"),
        )
        fig_h.update_layout(height=420)
        st.plotly_chart(fig_h, use_container_width=True)

# === TAB 4: Individual Stock Deep-Dive ===
with tab_stock:
    st.subheader("Individual Constituent Event History & Correlation")
    chosen_ticker = st.selectbox("Select Constituent", options=sorted(const_df.columns))
    stk_events = events_df[events_df["ticker"] == chosen_ticker].copy()

    if stk_events.empty:
        st.info("No events recorded for this constituent.")
    else:
        stk_summary = summarize_by_groups(stk_events, ["index_direction", "stock_behavior"])
        stk_summary["Mean Ret (%)"] = (stk_summary["mean_ret"] * 100).round(2)
        stk_summary["Alpha (%)"] = (stk_summary["mean_alpha"] * 100).round(2)
        stk_summary["Win Rate (%)"] = (stk_summary["win_rate"] * 100).round(1)
        st.dataframe(
            stk_summary[
                ["index_direction", "stock_behavior", "horizon", "n", "Mean Ret (%)", "Alpha (%)", "Win Rate (%)"]
            ],
            use_container_width=True,
            hide_index=True,
        )

        # Rolling correlation chart for this stock
        daily_idx = index_close.pct_change()
        daily_stk = const_df[chosen_ticker].pct_change()
        stk_corr = daily_stk.rolling(corr_window, min_periods=max(10, corr_window // 2)).corr(
            daily_idx
        )
        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Scatter(x=stk_corr.index, y=stk_corr, name=f"{chosen_ticker} Rolling {corr_window}D Corr")
        )
        fig_sc.add_hline(y=inv_corr_thresh, line_dash="dash", line_color="teal", annotation_text="Inverse")
        fig_sc.add_hline(y=high_corr_thresh, line_dash="dash", line_color="purple", annotation_text="High Pos")
        fig_sc.update_layout(
            title=f"{chosen_ticker} vs. {INDICES[index_key].name} Rolling {corr_window}D Correlation",
            yaxis_title="Pearson Correlation (ρ)",
            height=380,
        )
        st.plotly_chart(fig_sc, use_container_width=True)
