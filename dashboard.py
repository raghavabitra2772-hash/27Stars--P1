"""Institutional Equity Research Dashboard — Monthly Reversal & 15-Year Constituent Repository."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analyzer import get_historical_month_basket, run_enhanced_monthly_strategy
from src.constituents import INDICES, fetch_index_and_constituents_with_volume, fetch_nifty_sectors
from src.nwog_macro import fetch_nifty_nwog_macro_zones
from src.repository import REPO_DIR, generate_all_repositories

st.set_page_config(
    page_title="Systematic Reversal Research | NIFTY 50 · S&P 500 · NASDAQ 100",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Formal Institutional Styling (Light Editorial / Asset Management Aesthetic)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1420px;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    /* Executive Header */
    .report-kicker {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #0F3D5E;
        margin-bottom: 0.35rem;
    }
    .report-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin-bottom: 0.4rem;
    }
    .report-subtitle {
        font-size: 0.92rem;
        color: #475569;
        margin-bottom: 1.2rem;
        max-width: 920px;
        line-height: 1.5;
    }
    .section-header {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #334155;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.45rem;
        margin-top: 1.2rem;
        margin-bottom: 0.9rem;
    }

    /* Institutional KPI Cards */
    .exec-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #0F3D5E;
        border-radius: 6px;
        padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        margin-bottom: 14px;
    }
    .exec-card.sp { border-top-color: #2563EB; }
    .exec-card.ndx { border-top-color: #7C3AED; }
    .exec-card-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid #F1F5F9;
    }
    .exec-card-name { font-size: 1.02rem; font-weight: 700; color: #0F172A; }
    .exec-card-ticker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.76rem;
        color: #64748B;
        background: #F1F5F9;
        padding: 2px 7px;
        border-radius: 4px;
    }
    .exec-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 12px 16px;
    }
    .exec-metric-label {
        font-size: 0.70rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 2px;
    }
    .exec-metric-val {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.22rem;
        font-weight: 600;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
    }
    .exec-metric-sub {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 1px;
    }
    .pos { color: #047857 !important; font-weight: 600; }
    .neg { color: #B91C1C !important; font-weight: 600; }

    /* Minimal Underline Tabs */
    div[data-testid="stTabs"] button {
        font-size: 0.88rem;
        font-weight: 600;
        color: #475569;
        padding: 0.6rem 1rem;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #0F3D5E;
    }

    /* Clean Metric Containers */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 12px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.35rem;
        color: #0F172A;
    }

    /* Subtle Research Footnote */
    .footnote {
        font-size: 0.76rem;
        color: #64748B;
        background: #F1F5F9;
        border-left: 3px solid #94A3B8;
        padding: 10px 14px;
        border-radius: 0 4px 4px 0;
        margin-top: 12px;
        line-height: 1.45;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter, sans-serif", size=12, color="#1E293B"),
    title_font=dict(size=14, color="#0F172A"),
    xaxis=dict(
        showgrid=False,
        linecolor="#CBD5E1",
        tickfont=dict(color="#475569", size=11),
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="#F1F5F9",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color="#475569", size=11),
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        font=dict(size=11, color="#334155"),
    ),
    margin=dict(l=30, r=24, t=54, b=28),
)

TARGET_INDICES = [
    ("NIFTY_50", "NIFTY 50", "#0F3D5E", ""),
    ("SP_500", "S&P 500", "#2563EB", "sp"),
    ("NASDAQ_100", "NASDAQ 100", "#7C3AED", "ndx"),
]

MODE_OPTIONS = {
    "Dynamic Regime Router (Auto 0M / 2M / Cash)": "dynamic_router",
    "0M + 2M Blend (50/50 — Skip Month 2)": "0m_2m_blend",
    "Averaged Entry (1× at 0M, +1× at 2M, Hold to 3M)": "0m_2m_avg",
    "3-Month Staggered Hold (Equal 0M / 1M / 2M)": "3m_staggered",
    "Immediate Entry (0M Lag — 1-Month Hold)": "1m",
    "1-Month Delayed Entry (1M Lag)": "1m_lag",
    "2-Month Delayed Entry (2M Lag)": "2m_lag",
}

SHIELD_OPTIONS = {
    "Simple 50-DMA Half (100% / 50%)": "50dma_half",
    "None — Always 100% Invested": "none",
    "3-Tier DMA Ladder (100% / 50% / 25%)": "3tier_100_50_25",
    "Strict 50-DMA Cash (100% / 0%)": "50dma_cash",
}

SELECTION_OPTIONS = {
    "Volume Capitulation (Bottom 2N → Top N RelVol)": "vol_capitulation",
    "Standard Bottom N (Raw 1M Drop)": "raw",
    "Volume-Amplified Drop (Drop × RelVol)": "drop_x_relvol",
}

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="report-kicker">Parameters</div>', unsafe_allow_html=True)
    st.markdown("### Strategy Configuration")

    period = st.selectbox("Evaluation Horizon", options=["5y", "10y", "15y"], index=0)
    top_n = st.select_slider("Constituent Selection (Worst N)", options=[3, 5, 10], value=5)
    selection_label = st.selectbox(
        "Stock Selection Signal",
        options=list(SELECTION_OPTIONS.keys()),
        index=0,
        help="RelVol = 21-day avg volume / 126-day avg volume. High RelVol filters for institutional capitulation.",
    )
    rebalance_label = st.selectbox("Execution & Lag Model", options=list(MODE_OPTIONS.keys()), index=0)
    shield_label = st.selectbox(
        "DMA Risk Shield",
        options=list(SHIELD_OPTIONS.keys()),
        index=0,
        help="Optional position-sizing shield based on Index vs. 50-DMA & 200-DMA. Choose 'None' to stay 100% invested.",
    )
    weighting_label = st.radio(
        "Portfolio Weighting",
        options=[
            "Equal Weight",
            "Relative-Volume Weighted (RelVol)",
            "Trifecta (SMT + Pure Bull NWOG/Macro 1.5× + RelVol)",
            "RelVol + Pure Bull NWOG/Macro 1.5×",
            "Sector SMT (42D) + RelVol Combined",
            "Sector SMT (42D) Tilted",
            "Inverse Volatility (20-Day)",
        ],
        index=0,
        help="Trifecta combines RelVol × Sector SMT (42D) × 1.50x Pure Bull NWOG/Macro boost (zero penalty on non-zone stocks, NIFTY 50).",
    )
    cost_bps = st.slider(
        "Round-Trip Transaction Cost (bps)",
        min_value=0,
        max_value=60,
        value=10,
        step=5,
        help="0 bps = Gross returns. 10 bps (0.10%) ≈ low-cost discount brokerage / ETF-style execution.",
    )
    only_index_up = st.checkbox("Restrict Entry to Prior-Month Index Gains", value=False)
    use_log_scale = st.checkbox("Logarithmic Equity Scale", value=(period == "15y"))

    st.divider()
    c_btn1, c_btn2 = st.columns(2)
    force_refresh = c_btn1.button("Refresh Data", width="stretch")
    rebuild_repo = c_btn2.button("Rebuild CSVs", width="stretch")

    st.markdown(
        """
        <div class="footnote">
        <strong>Methodology Note:</strong> Compare Strategy CAGR against the
        <em>Equal-Weight Same-Stocks Baseline</em> to isolate reversal alpha from
        constituent survivorship bias.
        </div>
        """,
        unsafe_allow_html=True,
    )

weighting_val = (
    "trifecta"
    if "Trifecta" in weighting_label
    else (
        "relvol_nwog"
        if "RelVol + Pure Bull" in weighting_label
        else (
            "smt_relvol"
            if "Combined" in weighting_label
            else (
                "smt"
                if "Sector SMT" in weighting_label
                else (
                    "rel_vol"
                    if "Relative-Volume" in weighting_label
                    else ("inv_vol" if "Inverse" in weighting_label else "equal")
                )
            )
        )
    )
)
selection_val = SELECTION_OPTIONS[selection_label]
rebalance_val = MODE_OPTIONS[rebalance_label]
shield_val = SHIELD_OPTIONS[shield_label]


@st.cache_data(ttl=3600, show_spinner="Loading market price & volume history...")
def load_all_three(lookback: str, refresh_token: bool) -> dict:
    data = {}
    for key, _, _, _ in TARGET_INDICES:
        idx, const, vol, dropped = fetch_index_and_constituents_with_volume(
            key, period=lookback, use_cache=not refresh_token
        )
        data[key] = (idx, const, vol, dropped)
    return data


@st.cache_data(ttl=3600, show_spinner="Loading NIFTY sectoral indices...")
def load_nifty_sectors(lookback: str, refresh_token: bool) -> pd.DataFrame:
    return fetch_nifty_sectors(period=lookback, use_cache=not refresh_token)


@st.cache_data(ttl=3600, show_spinner="Building NIFTY NWOG & CPI/FOMC Macro zones...")
def load_nifty_nwog_zones(lookback: str, refresh_token: bool) -> dict:
    return fetch_nifty_nwog_macro_zones(period=lookback, use_cache=not refresh_token)


@st.cache_data(ttl=3600, show_spinner="Loading 15-year constituent repository...")
def load_15y_repository(force_rebuild: bool) -> pd.DataFrame:
    master_path = REPO_DIR / "all_indices_15y_worst_performers.csv"
    if force_rebuild or not master_path.exists():
        generate_all_repositories(period="15y", top_n=10, use_cache=not force_rebuild)
    return pd.read_csv(master_path)


market_data = load_all_three(period, force_refresh)
nifty_sectors = load_nifty_sectors(period, force_refresh)
nifty_nwog_zones = load_nifty_nwog_zones(period, force_refresh)
repo_master_df = load_15y_repository(rebuild_repo)

results: dict = {}
for key, _, _, _ in TARGET_INDICES:
    idx, const, vol, _ = market_data[key]
    results[key] = run_enhanced_monthly_strategy(
        idx,
        const,
        top_n_worst=top_n,
        weighting=weighting_val,
        rebalance_mode=rebalance_val,
        only_index_up=only_index_up,
        cost_bps_per_rebal=float(cost_bps),
        dma_shield=shield_val,
        constituents_volume=vol,
        selection_mode=selection_val,
        sector_closes=(nifty_sectors if key == "NIFTY_50" else None),
        nwog_macro_zones=(nifty_nwog_zones if key == "NIFTY_50" else None),
    )


def _style_pct(val: float) -> str:
    if pd.isna(val):
        return ""
    if val > 0:
        return "color: #047857; font-weight: 600;"
    if val < 0:
        return "color: #B91C1C; font-weight: 600;"
    return "color: #64748B;"


def _style_smt(val: str) -> str:
    if not isinstance(val, str):
        return ""
    if val.startswith("Positive") or val.startswith("Pure Bull"):
        return "color: #047857; font-weight: 600;"
    if val.startswith("Caution") or val.startswith("Bear Combo"):
        return "color: #B45309; font-weight: 600;"
    return "color: #64748B;"


SMT_FILTER_OPTIONS = [
    "All Picks (No Filter)",
    "Pure Bull NWOG + Macro Only (1.50× Boost)",
    "Positive SMT Only (Bullish SMT + Sector Washout)",
    "Bullish SMT Only (Stock HL / Sector LL)",
    "Exclude Caution (Drop Isolated LL)",
]


def _filter_by_smt(df: pd.DataFrame, smt_filter: str) -> pd.DataFrame:
    if df.empty or smt_filter == "All Picks (No Filter)":
        return df
    if smt_filter.startswith("Pure Bull NWOG") and "nwog_pure_bull" in df.columns:
        return df[df["nwog_pure_bull"].fillna(False)].copy()
    if "smt_code" not in df.columns:
        return df
    if smt_filter.startswith("Positive SMT"):
        return df[df["smt_positive"].fillna(False)].copy()
    if smt_filter.startswith("Bullish SMT Only"):
        return df[df["smt_code"] == "BULL_SMT"].copy()
    if smt_filter.startswith("Exclude Caution"):
        return df[df["smt_code"] != "ISOLATED_LL"].copy()
    return df


def _render_smt_summary(df: pd.DataFrame, index_key: str, prefix: str = "Live"):
    if df.empty or "smt_code" not in df.columns or index_key != "NIFTY_50":
        return
    pos_tks = [t.replace(".NS", "") for t in df.loc[df["smt_positive"].fillna(False), "ticker"].tolist()]
    neg_tks = [t.replace(".NS", "") for t in df.loc[~df["smt_positive"].fillna(False), "ticker"].tolist()]
    pos_txt = ", ".join(pos_tks) if pos_tks else "None"
    neg_txt = ", ".join(neg_tks) if neg_tks else "None"
    nw_txt = "None"
    if "nwog_pure_bull" in df.columns:
        pb_tks = [t.replace(".NS", "") for t in df.loc[df["nwog_pure_bull"].fillna(False), "ticker"].tolist()]
        nw_txt = ", ".join(pb_tks) if pb_tks else "None"
    st.caption(
        f"**{prefix} Confirmation Breakdown:** "
        f"Positive Sector SMT: **`{pos_txt}`** · "
        f"Non-Positive SMT: **`{neg_txt}`** · "
        f"Pure Bull NWOG + Macro (`1.50×` Boost): **`{nw_txt}`**"
    )


# ---------------------------------------------------------------------------
# Executive Report Header
# ---------------------------------------------------------------------------
cost_tag = "Gross (0 bps)" if cost_bps == 0 else f"Net of {cost_bps} bps/rebalance"
st.markdown(
    f"""
    <div class="report-kicker">Quantitative Equity Research · Cross-Market Monthly Reversal</div>
    <div class="report-title">Monthly Constituent Reversal &amp; 15-Year Performance Terminal</div>
    <div class="report-subtitle">
        Comparative institutional analysis of monthly worst-performing constituents across
        <strong>NIFTY 50</strong>, <strong>S&amp;P 500</strong>, and <strong>NASDAQ 100</strong> —
        evaluating immediate (0M), delayed (1M / 2M), and averaged entry models
        &nbsp;|&nbsp; Active View: <strong>Bottom {top_n}</strong> · <strong>{rebalance_label}</strong> · <strong>{shield_label}</strong> · <strong>{cost_tag}</strong> · <strong>{period.upper()}</strong>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs (Formal, Clean, No Emojis)
# ---------------------------------------------------------------------------
tab_overview, tab_live, tab_repo, tab_cal, tab_freq = st.tabs(
    [
        "Overview & Performance",
        "Portfolio Baskets (Live & Historical)",
        "15-Year Stock Repository",
        "Calendar & Lag Attribution",
        "Constituent Frequency",
    ]
)

# === TAB 1: Overview & Performance ===
with tab_overview:
    cols = st.columns(3)
    summary_rows = []
    for col, (key, label, _, css_cls) in zip(cols, TARGET_INDICES):
        res = results[key]
        sm = res["strategy_metrics"]
        ew = res["ew_metrics"]
        bm = res["benchmark_metrics"]
        n_stk = market_data[key][1].shape[1]
        alpha_ew = (sm["cagr"] - ew["cagr"]) * 100
        alpha_cls = "pos" if alpha_ew >= 0 else "neg"

        with col:
            st.markdown(
                f"""
                <div class="exec-card {css_cls}">
                  <div class="exec-card-head">
                    <span class="exec-card-name">{label}</span>
                    <span class="exec-card-ticker">{INDICES[key].index_ticker} · {n_stk} stocks</span>
                  </div>
                  <div class="exec-grid">
                    <div>
                      <div class="exec-metric-label">Strategy CAGR</div>
                      <div class="exec-metric-val">{sm['cagr']*100:.2f}%</div>
                      <div class="exec-metric-sub {alpha_cls}">{alpha_ew:+.2f}% vs. EW Base</div>
                    </div>
                    <div>
                      <div class="exec-metric-label">EW Base / Index</div>
                      <div class="exec-metric-val">{ew['cagr']*100:.2f}%</div>
                      <div class="exec-metric-sub">Index B&amp;H: {bm['cagr']*100:.2f}%</div>
                    </div>
                    <div>
                      <div class="exec-metric-label">Sharpe Ratio</div>
                      <div class="exec-metric-val">{sm['sharpe']:.2f}</div>
                      <div class="exec-metric-sub">EW Base: {ew['sharpe']:.2f}</div>
                    </div>
                    <div>
                      <div class="exec-metric-label">Max Drawdown</div>
                      <div class="exec-metric-val neg">{sm['max_drawdown']*100:.1f}%</div>
                      <div class="exec-metric-sub">Index DD: {bm['max_drawdown']*100:.1f}%</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        summary_rows.append(
            {
                "Index": label,
                "Strategy CAGR (%)": round(sm["cagr"] * 100, 2),
                "EW Baseline (%)": round(ew["cagr"] * 100, 2),
                "Alpha vs. EW (%)": round(alpha_ew, 2),
                "Index B&H (%)": round(bm["cagr"] * 100, 2),
                "Total Return (%)": round(sm["total_return"] * 100, 1),
                "Sharpe Ratio": round(sm["sharpe"], 2),
                "Max Drawdown (%)": round(sm["max_drawdown"] * 100, 2),
                "Positive Months (%)": round(sm["win_months_pct"] * 100, 1),
            }
        )

    st.markdown('<div class="section-header">Cumulative Growth &amp; Benchmark Comparison</div>', unsafe_allow_html=True)
    fig_eq = go.Figure()
    for key, label, color, _ in TARGET_INDICES:
        m_df = results[key]["monthly_df"]
        if m_df.empty:
            continue
        fig_eq.add_trace(
            go.Scatter(
                x=m_df["exit_date"],
                y=m_df["strategy_equity"] * 100,
                name=f"{label} — Strategy",
                line=dict(color=color, width=2.4),
            )
        )
        fig_eq.add_trace(
            go.Scatter(
                x=m_df["exit_date"],
                y=m_df["ew_equity"] * 100,
                name=f"{label} — EW Baseline",
                line=dict(color=color, width=1.2, dash="dot"),
                opacity=0.65,
            )
        )
    fig_eq.update_layout(
        **PLOTLY_LAYOUT,
        title="Normalized Portfolio Value (Base = 100)",
        yaxis_title="Index Value (Base = 100)",
        yaxis_type="log" if use_log_scale else "linear",
        height=430,
        hovermode="x unified",
    )
    st.plotly_chart(fig_eq, width="stretch")

    c_dd, c_yr = st.columns([1, 1.15])
    with c_dd:
        fig_dd = go.Figure()
        for key, label, color, _ in TARGET_INDICES:
            m_df = results[key]["monthly_df"]
            if m_df.empty:
                continue
            fig_dd.add_trace(
                go.Scatter(
                    x=m_df["exit_date"],
                    y=m_df["strategy_dd"] * 100,
                    name=label,
                    line=dict(color=color, width=1.8),
                )
            )
        fig_dd.update_layout(
            **PLOTLY_LAYOUT,
            title="Historical Drawdown Profile (%)",
            yaxis_title="Drawdown (%)",
            height=340,
            hovermode="x unified",
        )
        st.plotly_chart(fig_dd, width="stretch")

    with c_yr:
        yr_frames = []
        for key, label, color, _ in TARGET_INDICES:
            m_df = results[key]["monthly_df"]
            if m_df.empty:
                continue
            tmp = m_df.copy()
            tmp["year"] = tmp["exit_date"].dt.year
            ann = tmp.groupby("year")["strategy_ret"].apply(lambda s: (1.0 + s).prod() - 1.0) * 100
            yr_frames.append(pd.DataFrame({"Year": ann.index, "Return (%)": ann.values, "Index": label}))
        if yr_frames:
            yr_all = pd.concat(yr_frames, ignore_index=True)
            fig_yr = px.bar(
                yr_all,
                x="Year",
                y="Return (%)",
                color="Index",
                barmode="group",
                color_discrete_map={"NIFTY 50": "#0F3D5E", "S&P 500": "#2563EB", "NASDAQ 100": "#7C3AED"},
                title="Calendar-Year Strategy Returns (%)",
            )
            fig_yr.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig_yr, width="stretch")

    st.markdown('<div class="section-header">Performance Summary Table</div>', unsafe_allow_html=True)
    sum_df = pd.DataFrame(summary_rows)
    st.dataframe(
        sum_df.style.map(_style_pct, subset=["Alpha vs. EW (%)"]).format(
            {
                "Strategy CAGR (%)": "{:.2f}%",
                "EW Baseline (%)": "{:.2f}%",
                "Alpha vs. EW (%)": "{:+.2f}%",
                "Index B&H (%)": "{:.2f}%",
                "Total Return (%)": "{:,.1f}%",
                "Sharpe Ratio": "{:.2f}",
                "Max Drawdown (%)": "{:.2f}%",
                "Positive Months (%)": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

def _render_advisory_box(regime: dict, chosen_model: str, chosen_shield: str, title_prefix: str = "Live"):
    """Render a formal institutional advisory panel explaining router & DMA shield recommendations."""
    if not regime:
        return
    eq_pct = int(round(regime["applied_scale"] * 100))
    if chosen_model.startswith("Dynamic") and regime["recommended_lag"] is None:
        eq_pct = 0
    cash_pct = 100 - eq_pct
    dma_status = "Below 200-DMA" if regime["below_200dma"] else ("Below 50-DMA" if regime["below_50dma"] else "Above 50-DMA")
    st.markdown(
        f"""
        <div class="exec-card" style="border-top-color:#0F3D5E; margin-top:6px;">
          <div class="exec-card-head">
            <span class="exec-card-name">{title_prefix} Regime Advisory &amp; Risk Shield ({regime['entry_date']})</span>
            <span class="exec-card-ticker">Prior 1M: {regime['prior_1m_ret']*100:+.2f}% · Streak: {regime['green_streak']}G · {dma_status}</span>
          </div>
          <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:16px;">
            <div>
              <div class="exec-metric-label">Recommended Entry Router</div>
              <div class="exec-metric-val" style="font-size:1.05rem;">{regime['recommended_leg']}</div>
              <div class="exec-metric-sub" style="font-family:Inter,sans-serif; margin-top:4px; line-height:1.4;">{regime['router_reason']}</div>
            </div>
            <div>
              <div class="exec-metric-label">Recommended Risk Shield</div>
              <div class="exec-metric-val" style="font-size:1.05rem;">{regime['recommended_shield']}</div>
              <div class="exec-metric-sub" style="font-family:Inter,sans-serif; margin-top:4px; line-height:1.4;">{regime['shield_reason']}</div>
            </div>
            <div>
              <div class="exec-metric-label">Your Active Deployment Choice</div>
              <div class="exec-metric-val" style="font-size:1.05rem; color:#0F3D5E;">{eq_pct}% Equity · {cash_pct}% Cash</div>
              <div class="exec-metric-sub" style="font-family:Inter,sans-serif; margin-top:4px; line-height:1.4;">
                Model: <strong>{chosen_model}</strong><br/>Shield: <strong>{chosen_shield}</strong>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# === TAB 2: Portfolio Baskets (Live & Historical) ===
with tab_live:
    st.markdown(
        '<div class="section-header">Live Portfolio Baskets — Regime Advisory &amp; All Entry Models</div>',
        unsafe_allow_html=True,
    )
    b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns([0.9, 1.15, 1.15, 1.05, 1.15])
    live_key = b_col1.selectbox(
        "Index Universe",
        options=[k for k, _, _, _ in TARGET_INDICES],
        format_func=lambda k: f"{INDICES[k].name} ({INDICES[k].index_ticker})",
        key="live_basket_idx",
    )
    live_sel_label = b_col2.selectbox(
        "Stock Selection Signal",
        options=list(SELECTION_OPTIONS.keys()),
        index=list(SELECTION_OPTIONS.keys()).index(selection_label),
        key="live_basket_sel",
    )
    live_mode_label = b_col3.selectbox(
        "Active Entry Model",
        options=list(MODE_OPTIONS.keys()),
        index=list(MODE_OPTIONS.keys()).index(rebalance_label),
        key="live_basket_mode",
    )
    live_shield_label = b_col4.selectbox(
        "Active DMA Risk Shield",
        options=list(SHIELD_OPTIONS.keys()),
        index=list(SHIELD_OPTIONS.keys()).index(shield_label),
        key="live_basket_shield",
    )
    live_smt_filter = b_col5.selectbox(
        "SMT / NWOG Filter (NIFTY 50)",
        options=SMT_FILTER_OPTIONS,
        index=0,
        key="live_smt_filter",
    )
    live_sel_code = SELECTION_OPTIONS[live_sel_label]
    live_mode_code = MODE_OPTIONS[live_mode_label]
    live_shield_code = SHIELD_OPTIONS[live_shield_label]
    l_idx, l_const, l_vol, _ = market_data[live_key]
    live_res = run_enhanced_monthly_strategy(
        l_idx,
        l_const,
        top_n_worst=top_n,
        weighting=weighting_val,
        rebalance_mode=live_mode_code,
        only_index_up=only_index_up,
        cost_bps_per_rebal=float(cost_bps),
        dma_shield=live_shield_code,
        constituents_volume=l_vol,
        selection_mode=live_sel_code,
        sector_closes=(nifty_sectors if live_key == "NIFTY_50" else None),
        nwog_macro_zones=(nifty_nwog_zones if live_key == "NIFTY_50" else None),
    )

    # Render Live Regime & Shield Recommendation Card
    _render_advisory_box(live_res["live_regime"], live_mode_label, live_shield_label, title_prefix="Live")

    # Combined Active Portfolio Basket for the selected entry model + shield
    comb_df_raw = live_res["active_strategy_basket_df"]
    _render_smt_summary(comb_df_raw, live_key, prefix="Live Portfolio")
    comb_df = _filter_by_smt(comb_df_raw, live_smt_filter)
    if not comb_df.empty:
        entry_d = comb_df["entry_date"].iloc[0]
        latest_d = comb_df["latest_date"].iloc[0]
        eq_wt_sum = float(comb_df["portfolio_weight"].sum())
        cash_wt = max(0.0, 1.0 - eq_wt_sum)
        port_mtd = float((comb_df["portfolio_weight"] * comb_df["mtd_ret"]).sum() * 100)
        st.markdown(
            f"**Combined Live Portfolio ({live_mode_label} · {live_sel_label})** · Entered `{entry_d}` · As of `{latest_d}` · "
            f"Equity `{eq_wt_sum*100:.0f}%` / Cash `{cash_wt*100:.0f}%` · Weighted MTD: **`{port_mtd:+.2f}%`**"
        )
        disp_comb = pd.DataFrame(
            {
                "Ticker": comb_df["ticker"],
                "Sector": comb_df["sector"],
                "Sector SMT (42D)": comb_df["smt_label"],
                "NWOG + Macro": comb_df["nwog_label"],
                "Bull Zone (₹)": comb_df["nwog_zone"],
                "Active Leg(s)": comb_df["legs"],
                "RelVol": comb_df["rel_vol"].round(2),
                "Target Weight": (comb_df["portfolio_weight"] * 100).round(2),
                "Last Price": comb_df["last_price"].round(2),
                "Prior Mo Ret": (comb_df["prior_month_ret"] * 100).round(2),
                "MTD Return": (comb_df["mtd_ret"] * 100).round(2),
            }
        )
        st.dataframe(
            disp_comb.style.map(_style_pct, subset=["Prior Mo Ret", "MTD Return"])
            .map(_style_smt, subset=["Sector SMT (42D)", "NWOG + Macro"])
            .format(
                {
                    "RelVol": "{:.2f}×",
                    "Target Weight": "{:.2f}%",
                    "Last Price": "{:,.2f}",
                    "Prior Mo Ret": "{:+.2f}%",
                    "MTD Return": "{:+.2f}%",
                },
                na_rep="—",
            ),
            width="stretch",
            hide_index=True,
        )
    elif not comb_df_raw.empty:
        st.info(f"No live positions match the active Sector SMT Filter (`{live_smt_filter}`).")
    else:
        st.info("Active selection allocates **100% to Cash / Liquid Fund** this month (due to 4+ green-month pause or strict 50-DMA cash shield).")

    # Current-Month (MTD) Worst Losers & Best Gainers Live Tracker
    mtd_all_df = live_res.get("mtd_all_df", pd.DataFrame())
    if not mtd_all_df.empty:
        mtd_mo = mtd_all_df["month_label"].iloc[0]
        mtd_base = mtd_all_df["base_date"].iloc[0]
        mtd_asof = mtd_all_df["as_of"].iloc[0]
        n_gainers = int((mtd_all_df["mtd_ret"] > 0).sum())
        n_losers = int((mtd_all_df["mtd_ret"] < 0).sum())
        n_flat = int(len(mtd_all_df) - n_gainers - n_losers)
        proj_volcap_tks = mtd_all_df.loc[mtd_all_df["in_projected_volcap"], "ticker"].tolist()

        st.markdown(
            f'<div class="section-header">Current-Month Live Movers ({mtd_mo}) — Worst Losers &amp; Best Gainers</div>',
            unsafe_allow_html=True,
        )
        m_hdr_c1, m_hdr_c2 = st.columns([3.4, 1.0])
        with m_hdr_c1:
            st.caption(
                f"Live Month-to-Date performance from prior month-end ({mtd_base}) through latest close ({mtd_asof}) · "
                f"Breadth: {n_gainers} Gainers / {n_losers} Losers"
                + (f" / {n_flat} Unchanged" if n_flat else "")
                + (
                    f" · Projected Next-Month VolCap Top {top_n}: {', '.join(proj_volcap_tks)}"
                    if proj_volcap_tks
                    else ""
                )
            )
        with m_hdr_c2:
            movers_n_opt = st.selectbox(
                "Show Top N Movers",
                options=[5, 10, 15, "All"],
                index=1,
                key="live_mtd_movers_n",
                label_visibility="collapsed",
            )

        n_show = len(mtd_all_df) if movers_n_opt == "All" else int(movers_n_opt)
        losers_df = mtd_all_df.sort_values("mtd_ret", ascending=True).head(n_show)
        gainers_df = mtd_all_df.sort_values("mtd_ret", ascending=False).head(n_show)

        mv_col1, mv_col2 = st.columns(2)
        with mv_col1:
            avg_l = float(losers_df["mtd_ret"].mean() * 100)
            st.markdown(
                f"**Worst Losers — Bottom {len(losers_df)} MTD** · Avg `{avg_l:+.2f}%`"
            )
            if live_key == "NIFTY_50":
                disp_l = pd.DataFrame(
                    {
                        "#": losers_df["loser_rank"],
                        "Ticker": losers_df["ticker"],
                        "Sector": losers_df["sector"],
                        "Price": losers_df["last_price"].round(2),
                        "MTD Ret": (losers_df["mtd_ret"] * 100).round(2),
                        "Prior Mo": (losers_df["prior_month_ret"] * 100).round(2),
                        "RelVol": losers_df["rel_vol"].round(2),
                        "Sector SMT (42D)": losers_df["smt_label"],
                        "NWOG + Macro": losers_df["nwog_label"],
                        "Next-Mo VolCap": np.where(losers_df["in_projected_volcap"], f"Top {top_n}", "—"),
                    }
                )
                st.dataframe(
                    disp_l.style.map(_style_pct, subset=["MTD Ret", "Prior Mo"])
                    .map(_style_smt, subset=["Sector SMT (42D)", "NWOG + Macro"])
                    .format(
                        {"Price": "{:,.2f}", "MTD Ret": "{:+.2f}%", "Prior Mo": "{:+.2f}%", "RelVol": "{:.2f}×"},
                        na_rep="—",
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                disp_l = pd.DataFrame(
                    {
                        "#": losers_df["loser_rank"],
                        "Ticker": losers_df["ticker"],
                        "Price": losers_df["last_price"].round(2),
                        "MTD Ret": (losers_df["mtd_ret"] * 100).round(2),
                        "Prior Mo": (losers_df["prior_month_ret"] * 100).round(2),
                        "RelVol": losers_df["rel_vol"].round(2),
                        "Next-Mo VolCap": np.where(losers_df["in_projected_volcap"], f"Top {top_n}", "—"),
                    }
                )
                st.dataframe(
                    disp_l.style.map(_style_pct, subset=["MTD Ret", "Prior Mo"]).format(
                        {"Price": "{:,.2f}", "MTD Ret": "{:+.2f}%", "Prior Mo": "{:+.2f}%", "RelVol": "{:.2f}×"},
                        na_rep="—",
                    ),
                    width="stretch",
                    hide_index=True,
                )

        with mv_col2:
            avg_g = float(gainers_df["mtd_ret"].mean() * 100)
            st.markdown(
                f"**Best Gainers — Top {len(gainers_df)} MTD** · Avg `{avg_g:+.2f}%`"
            )
            if live_key == "NIFTY_50":
                disp_g = pd.DataFrame(
                    {
                        "#": gainers_df["gainer_rank"],
                        "Ticker": gainers_df["ticker"],
                        "Sector": gainers_df["sector"],
                        "Price": gainers_df["last_price"].round(2),
                        "MTD Ret": (gainers_df["mtd_ret"] * 100).round(2),
                        "Prior Mo": (gainers_df["prior_month_ret"] * 100).round(2),
                        "RelVol": gainers_df["rel_vol"].round(2),
                    }
                )
            else:
                disp_g = pd.DataFrame(
                    {
                        "#": gainers_df["gainer_rank"],
                        "Ticker": gainers_df["ticker"],
                        "Price": gainers_df["last_price"].round(2),
                        "MTD Ret": (gainers_df["mtd_ret"] * 100).round(2),
                        "Prior Mo": (gainers_df["prior_month_ret"] * 100).round(2),
                        "RelVol": gainers_df["rel_vol"].round(2),
                    }
                )
            st.dataframe(
                disp_g.style.map(_style_pct, subset=["MTD Ret", "Prior Mo"]).format(
                    {"Price": "{:,.2f}", "MTD Ret": "{:+.2f}%", "Prior Mo": "{:+.2f}%", "RelVol": "{:.2f}×"},
                    na_rep="—",
                ),
                width="stretch",
                hide_index=True,
            )

    # Individual Leg Baskets: 0M, 1M Delayed, 2M Delayed, and Upcoming MTD Watchlist
    st.markdown(
        '<div class="section-header">Component Leg Baskets (0M · 1M Delayed · 2M Delayed) &amp; Upcoming Watchlist</div>',
        unsafe_allow_html=True,
    )
    row1_c1, row1_c2 = st.columns(2)
    row2_c1, row2_c2 = st.columns(2)

    cur_df = _filter_by_smt(live_res["current_picks_df"], live_smt_filter)
    d1_df = _filter_by_smt(live_res["delayed_1m_picks_df"], live_smt_filter)
    d2_df = _filter_by_smt(live_res["delayed_2m_picks_df"], live_smt_filter)
    mtd_df = live_res["mtd_watchlist_df"]

    def _render_leg_table(container, title_txt: str, df_leg: pd.DataFrame):
        with container:
            if df_leg.empty:
                st.info(f"No picks matching filter for {title_txt}.")
                return
            sig_m = df_leg["signal_month"].iloc[0]
            avg_mtd = df_leg["mtd_ret"].mean() * 100
            st.markdown(f"**{title_txt}** · Signal `{sig_m}` · Avg MTD `{avg_mtd:+.2f}%`")
            disp = pd.DataFrame(
                {
                    "Ticker": df_leg["ticker"],
                    "Sector": df_leg["sector"],
                    "Sector SMT (42D)": df_leg["smt_label"],
                    "NWOG + Macro": df_leg["nwog_label"],
                    "Price": df_leg["last_price"].round(2),
                    "RelVol": df_leg["rel_vol"].round(2),
                    "Signal Drop": (df_leg["signal_month_drop"] * 100).round(2),
                    "MTD Ret": (df_leg["mtd_ret"] * 100).round(2),
                    "Leg Wt": (df_leg["weight"] * 100).round(1),
                }
            )
            st.dataframe(
                disp.style.map(_style_pct, subset=["Signal Drop", "MTD Ret"])
                .map(_style_smt, subset=["Sector SMT (42D)", "NWOG + Macro"])
                .format(
                    {"Price": "{:,.2f}", "RelVol": "{:.2f}×", "Signal Drop": "{:+.2f}%", "MTD Ret": "{:+.2f}%", "Leg Wt": "{:.1f}%"},
                    na_rep="—",
                ),
                width="stretch",
                hide_index=True,
            )

    _render_leg_table(row1_c1, "0M Immediate Entry Basket", cur_df)
    _render_leg_table(row1_c2, "1M Delayed Entry Basket (1M Lag)", d1_df)
    _render_leg_table(row2_c1, "2M Delayed Entry Basket (2M Lag)", d2_df)

    with row2_c2:
        if not mtd_df.empty:
            as_of = mtd_df["as_of"].iloc[0]
            st.markdown(f"**Upcoming Month-End Watchlist** · MTD as of `{as_of}`")
            disp_w = pd.DataFrame(
                {
                    "Ticker": mtd_df["ticker"],
                    "Price": mtd_df["last_price"].round(2),
                    "MTD Ret": (mtd_df["mtd_ret"] * 100).round(2),
                    "Prior Mo": (mtd_df["prior_month_ret"] * 100).round(2),
                    "Next Wt": (mtd_df["suggested_weight"] * 100).round(1),
                }
            )
            st.dataframe(
                disp_w.style.map(_style_pct, subset=["MTD Ret", "Prior Mo"]).format(
                    {"Price": "{:,.2f}", "MTD Ret": "{:+.2f}%", "Prior Mo": "{:+.2f}%", "Next Wt": "{:.1f}%"}
                ),
                width="stretch",
                hide_index=True,
            )

    # -----------------------------------------------------------------------
    # Section B: Historical Portfolio Baskets Explorer
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="section-header">Historical Portfolio Baskets — Month-by-Month Reconstruction</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Select any historical month to inspect the exact portfolio basket, constituent weights, entry legs, "
        "and realized stock-by-stock contribution under your chosen execution model."
    )

    h_c1, h_c2, h_c3, h_c4, h_c5, h_c6 = st.columns([0.85, 1.1, 1.1, 1.0, 0.75, 1.1])
    hist_key = h_c1.selectbox(
        "Historical Index",
        options=[k for k, _, _, _ in TARGET_INDICES],
        format_func=lambda k: f"{INDICES[k].name} ({INDICES[k].index_ticker})",
        key="hist_basket_idx",
    )
    hist_sel_label = h_c2.selectbox(
        "Historical Stock Selection",
        options=list(SELECTION_OPTIONS.keys()),
        index=list(SELECTION_OPTIONS.keys()).index(selection_label),
        key="hist_basket_sel",
    )
    hist_mode_label = h_c3.selectbox(
        "Historical Entry Strategy",
        options=list(MODE_OPTIONS.keys()),
        index=list(MODE_OPTIONS.keys()).index(rebalance_label),
        key="hist_basket_mode",
    )
    hist_shield_label = h_c4.selectbox(
        "Historical DMA Shield",
        options=list(SHIELD_OPTIONS.keys()),
        index=list(SHIELD_OPTIONS.keys()).index(shield_label),
        key="hist_basket_shield",
    )
    hist_sel_code = SELECTION_OPTIONS[hist_sel_label]
    hist_mode_code = MODE_OPTIONS[hist_mode_label]
    hist_shield_code = SHIELD_OPTIONS[hist_shield_label]

    h_idx, h_const, h_vol, _ = market_data[hist_key]
    m_ends_hist = (
        pd.Series(h_idx.index, index=h_idx.index)
        .groupby(h_idx.index.to_period("M"))
        .last()
        .sort_values()
    )
    available_months = [pd.Timestamp(d).strftime("%Y-%m") for d in m_ends_hist.values[3:-1]][::-1]
    selected_hist_month = h_c5.selectbox(
        "Entry Month-End",
        options=available_months,
        index=0,
        key="hist_month_sel",
    )
    hist_smt_filter = h_c6.selectbox(
        "SMT / NWOG Filter (NIFTY 50)",
        options=SMT_FILTER_OPTIONS,
        index=0,
        key="hist_smt_filter",
    )

    h_meta, h_basket_df_raw = get_historical_month_basket(
        h_idx,
        h_const,
        entry_month=selected_hist_month,
        top_n_worst=top_n,
        weighting=weighting_val,
        rebalance_mode=hist_mode_code,
        only_index_up=only_index_up,
        dma_shield=hist_shield_code,
        constituents_volume=h_vol,
        selection_mode=hist_sel_code,
        sector_closes=(nifty_sectors if hist_key == "NIFTY_50" else None),
        nwog_macro_zones=(nifty_nwog_zones if hist_key == "NIFTY_50" else None),
    )

    if h_meta:
        _render_advisory_box(h_meta, hist_mode_label, hist_shield_label, title_prefix=f"Historical ({selected_hist_month})")
        _render_smt_summary(h_basket_df_raw, hist_key, prefix=f"Historical ({selected_hist_month})")
        h_basket_df = _filter_by_smt(h_basket_df_raw, hist_smt_filter)

        mk1, mk2, mk3, mk4, mk5 = st.columns(5)
        mk1.metric("Holding Window", f"{h_meta['entry_date']}", f"→ {h_meta['exit_date']}")
        mk2.metric(
            "Realized Portfolio Return",
            f"{h_meta['portfolio_ret']*100:+.2f}%",
            f"{h_meta['excess_vs_index']*100:+.2f}% vs. Index",
        )
        mk3.metric(
            "EW Same-Stocks Return",
            f"{h_meta['ew_ret']*100:+.2f}%",
            f"{h_meta['excess_vs_ew']*100:+.2f}% Alpha vs. EW",
        )
        mk4.metric("Index Return", f"{h_meta['index_ret']*100:+.2f}%")
        mk5.metric("Equity / Cash", f"{(1-h_meta['cash_weight'])*100:.0f}% / {h_meta['cash_weight']*100:.0f}%")

        if not h_basket_df.empty:
            hb_c1, hb_c2 = st.columns([1.6, 1.0])
            with hb_c1:
                disp_hb = pd.DataFrame(
                    {
                        "Ticker": h_basket_df["ticker"],
                        "Sector": h_basket_df["sector"],
                        "Sector SMT (42D)": h_basket_df["smt_label"],
                        "NWOG + Macro": h_basket_df["nwog_label"],
                        "Bull Zone (₹)": h_basket_df["nwog_zone"],
                        "Leg": h_basket_df["leg"],
                        "Signal Mo": h_basket_df["signal_month"],
                        "RelVol": h_basket_df["rel_vol"].round(2),
                        "Signal Drop": (h_basket_df["signal_drop"] * 100).round(2),
                        "Entry Price": h_basket_df["entry_price"].round(2),
                        "Exit Price": h_basket_df["exit_price"].round(2),
                        "Weight": (h_basket_df["portfolio_weight"] * 100).round(2),
                        "Realized Ret": (h_basket_df["held_ret"] * 100).round(2),
                        "Contribution": (h_basket_df["contribution"] * 100).round(2),
                    }
                )
                st.dataframe(
                    disp_hb.style.map(_style_pct, subset=["Signal Drop", "Realized Ret", "Contribution"])
                    .map(_style_smt, subset=["Sector SMT (42D)", "NWOG + Macro"])
                    .format(
                        {
                            "RelVol": "{:.2f}×",
                            "Signal Drop": "{:+.2f}%",
                            "Entry Price": "{:,.2f}",
                            "Exit Price": "{:,.2f}",
                            "Weight": "{:.2f}%",
                            "Realized Ret": "{:+.2f}%",
                            "Contribution": "{:+.2f}%",
                        },
                        na_rep="—",
                    ),
                    width="stretch",
                    hide_index=True,
                )
            with hb_c2:
                contrib_plot = h_basket_df.copy()
                contrib_plot["Label"] = contrib_plot["ticker"] + " (" + contrib_plot["leg"] + ")"
                contrib_plot["Contribution (%)"] = contrib_plot["contribution"] * 100.0
                contrib_plot["Color"] = contrib_plot["Contribution (%)"].apply(
                    lambda x: "Positive" if x >= 0 else "Negative"
                )
                fig_cb = px.bar(
                    contrib_plot.sort_values("Contribution (%)"),
                    x="Contribution (%)",
                    y="Label",
                    orientation="h",
                    color="Color",
                    color_discrete_map={"Positive": "#047857", "Negative": "#B91C1C"},
                    title=f"Return Attribution ({h_meta['entry_date']} → {h_meta['exit_date']})",
                )
                fig_cb.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False)
                st.plotly_chart(fig_cb, width="stretch")
        elif not h_basket_df_raw.empty:
            st.info(f"No positions in {selected_hist_month} match `{hist_smt_filter}`.")
        else:
            st.info("No active equity positions in this month (100% Cash due to exhaustion pause or risk shield).")

    # Full Historical Regime & Decision Log for all months
    st.markdown(
        f'<div class="section-header">All Historical Months — Router &amp; Risk Shield Decision Log ({INDICES[hist_key].name} · {hist_sel_label})</div>',
        unsafe_allow_html=True,
    )
    hist_full_res = run_enhanced_monthly_strategy(
        h_idx,
        h_const,
        top_n_worst=top_n,
        weighting=weighting_val,
        rebalance_mode=hist_mode_code,
        only_index_up=only_index_up,
        cost_bps_per_rebal=float(cost_bps),
        dma_shield=hist_shield_code,
        constituents_volume=h_vol,
        selection_mode=hist_sel_code,
        sector_closes=(nifty_sectors if hist_key == "NIFTY_50" else None),
        nwog_macro_zones=(nifty_nwog_zones if hist_key == "NIFTY_50" else None),
    )
    hm_df = hist_full_res["monthly_df"]
    if not hm_df.empty:
        log_disp = pd.DataFrame(
            {
                "Entry Mo": hm_df["entry_month"],
                "Prior 1M Idx": (hm_df["prev_month_index_ret"] * 100).round(2),
                "Streak": hm_df["green_streak"],
                "50-DMA": hm_df["below_50dma"].map(lambda b: "Below 50-DMA" if b else "Above 50-DMA"),
                "Rec. Leg": hm_df["recommended_leg"],
                "Rec. Shield": hm_df["recommended_shield"],
                "Exposure": (hm_df["applied_exposure"] * 100).round(0),
                "Strategy Ret": (hm_df["strategy_ret"] * 100).round(2),
                "Index Ret": (hm_df["benchmark_ret"] * 100).round(2),
                "Router Rationale": hm_df["router_reason"],
            }
        ).iloc[::-1]
        st.dataframe(
            log_disp.style.map(_style_pct, subset=["Prior 1M Idx", "Strategy Ret", "Index Ret"]).format(
                {
                    "Prior 1M Idx": "{:+.2f}%",
                    "Exposure": "{:.0f}%",
                    "Strategy Ret": "{:+.2f}%",
                    "Index Ret": "{:+.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
            height=420,
        )

# === TAB 3: 15-Year Stock Repository ===
with tab_repo:
    st.markdown(
        '<div class="section-header">15-Year Month-Wise Constituent Repository (2012 – 2026)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Complete historical archive of monthly worst-performing constituents (180 months × Bottom 10 per index). "
        "Toggle between Standard Bottom N (ranked by raw 1M drop) and Volume Capitulation (top N highest 21D/126D RelVol within each month's Bottom 10)."
    )

    REPO_SEL_MODES = [
        "Standard Bottom N (Raw 1M Drop)",
        "Volume Capitulation (Bottom 2N → Top N RelVol)",
    ]
    default_repo_sel_idx = 0 if selection_val == "raw" else 1
    repo_sel_mode = st.radio(
        "Repository Stock Selection Mode",
        options=REPO_SEL_MODES,
        index=default_repo_sel_idx,
        horizontal=True,
        key="repo_sel_mode",
    )
    use_cap_repo = repo_sel_mode.startswith("Volume Capitulation")

    f1, f2, f3, f4, f5 = st.columns([1.2, 1.3, 1.0, 1.1, 1.3])
    repo_idx_key = f1.selectbox(
        "Index Universe",
        options=["NIFTY_50", "SP_500", "NASDAQ_100"],
        format_func=lambda k: INDICES[k].name,
        key="repo_idx_sel",
    )
    sub_repo = repo_master_df[repo_master_df["index_key"] == repo_idx_key].copy()
    if "cap_rank" not in sub_repo.columns:
        sub_repo["cap_rank"] = sub_repo["rank"]
    if "rel_vol" not in sub_repo.columns:
        sub_repo["rel_vol"] = np.nan

    min_yr, max_yr = int(sub_repo["year"].min()), int(sub_repo["year"].max())
    yr_range = f2.slider("Year Range", min_value=min_yr, max_value=max_yr, value=(min_yr, max_yr))
    cutoff_label = "Top N by RelVol (in Bottom 2N)" if use_cap_repo else "Rank Cutoff"
    max_rank = f3.selectbox(
        cutoff_label,
        options=[3, 5, 10],
        index=1,
        format_func=lambda r: (f"Top {r} of Bot {min(10, r * 2)}" if use_cap_repo else f"Bottom {r}"),
    )
    all_months = ["All Months"] + sorted(sub_repo["signal_month"].unique().tolist(), reverse=True)
    chosen_month = f4.selectbox("Signal Month", options=all_months)
    ticker_query = f5.text_input("Filter by Ticker", placeholder="e.g. TCS, INFY, NVDA").strip().upper()

    sub_yr = sub_repo[
        (sub_repo["year"] >= yr_range[0]) & (sub_repo["year"] <= yr_range[1])
    ].copy()
    if use_cap_repo:
        pool_limit = min(10, max_rank * 2)
        pool_df = sub_yr[sub_yr["rank"] <= pool_limit].copy()
        pool_df["_rv_sort"] = pool_df["rel_vol"].fillna(-1.0)
        pool_df = pool_df.sort_values(
            ["signal_month", "_rv_sort", "rank"], ascending=[True, False, True]
        )
        pool_df["cap_rank"] = pool_df.groupby("signal_month").cumcount() + 1
        filtered = pool_df[pool_df["cap_rank"] <= max_rank].drop(columns=["_rv_sort"]).copy()
    else:
        filtered = sub_yr[sub_yr["rank"] <= max_rank].copy()
    if chosen_month != "All Months":
        filtered = filtered[filtered["signal_month"] == chosen_month]
    if ticker_query:
        filtered = filtered[filtered["ticker"].str.upper().str.contains(ticker_query, na=False)]

    rk1, rk2, rk3, rk4, rk5, rk6 = st.columns(6)
    rk1.metric("Observations", f"{len(filtered):,}")
    for col_kpi, col_name, title_k in [
        (rk2, "ret_0m", "0M Entry Mean"),
        (rk3, "ret_1m_lag", "1M Lag Mean"),
        (rk4, "ret_2m_lag", "2M Lag Mean"),
        (rk5, "ret_3m_hold", "3M Hold Mean"),
        (rk6, "ret_avg_0m_2m", "0M+2M Avg Mean"),
    ]:
        s_valid = filtered[col_name].dropna()
        if not s_valid.empty:
            col_kpi.metric(title_k, f"{s_valid.mean()*100:+.2f}%", f"Hit Rate {(s_valid > 0).mean()*100:.1f}%")
        else:
            col_kpi.metric(title_k, "N/A")

    if not filtered.empty:
        avg_bars = pd.DataFrame(
            {
                "Entry Model": ["0M Immediate", "1M Delayed", "2M Delayed", "3M Full Hold", "0M + 2M Averaged"],
                "Mean Return (%)": [
                    filtered["ret_0m"].mean() * 100,
                    filtered["ret_1m_lag"].mean() * 100,
                    filtered["ret_2m_lag"].mean() * 100,
                    filtered["ret_3m_hold"].mean() * 100,
                    filtered["ret_avg_0m_2m"].mean() * 100,
                ],
                "Hit Rate (%)": [
                    (filtered["ret_0m"].dropna() > 0).mean() * 100,
                    (filtered["ret_1m_lag"].dropna() > 0).mean() * 100,
                    (filtered["ret_2m_lag"].dropna() > 0).mean() * 100,
                    (filtered["ret_3m_hold"].dropna() > 0).mean() * 100,
                    (filtered["ret_avg_0m_2m"].dropna() > 0).mean() * 100,
                ],
            }
        )
        mode_tag = f"Volume Capitulation Top {max_rank} of Bottom 10" if use_cap_repo else f"Standard Bottom {max_rank}"
        fig_rb = px.bar(
            avg_bars,
            x="Entry Model",
            y="Mean Return (%)",
            text=avg_bars["Mean Return (%)"].map(lambda x: f"{x:+.2f}%"),
            color="Hit Rate (%)",
            color_continuous_scale=["#94A3B8", "#0F3D5E", "#047857"],
            title=f"Realized Return & Hit Rate — {mode_tag} ({len(filtered):,} Records)",
        )
        fig_rb.update_traces(textposition="outside")
        fig_rb.update_layout(**PLOTLY_LAYOUT, height=320)
        st.plotly_chart(fig_rb, width="stretch")

    sort_col_disp = "Cap Rank" if use_cap_repo else "Drop Rank"
    disp_repo = pd.DataFrame(
        {
            "Signal Month": filtered["signal_month"],
            "Cap Rank": filtered["cap_rank"],
            "Drop Rank": filtered["rank"],
            "Ticker": filtered["ticker"],
            "RelVol": filtered["rel_vol"].round(2),
            "Signal Price": filtered["signal_price"],
            "Signal Drop": (filtered["signal_month_ret"] * 100).round(2),
            "0M Buy": (filtered["ret_0m"] * 100).round(2),
            "1M Lag": (filtered["ret_1m_lag"] * 100).round(2),
            "2M Lag": (filtered["ret_2m_lag"] * 100).round(2),
            "3M Hold": (filtered["ret_3m_hold"] * 100).round(2),
            "0M+2M Avg": (filtered["ret_avg_0m_2m"] * 100).round(2),
        }
    ).sort_values(["Signal Month", sort_col_disp], ascending=[False, True])

    pct_cols = ["Signal Drop", "0M Buy", "1M Lag", "2M Lag", "3M Hold", "0M+2M Avg"]
    st.dataframe(
        disp_repo.style.map(_style_pct, subset=pct_cols).format(
            {"RelVol": "{:.2f}×", "Signal Price": "{:,.2f}", **{c: "{:+.2f}%" for c in pct_cols}}, na_rep="—"
        ),
        width="stretch",
        hide_index=True,
        height=470,
    )

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label=f"Export Filtered Slice ({len(filtered):,} rows · CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"{repo_idx_key.lower()}_filtered_repository.csv",
        mime="text/csv",
        width="stretch",
    )
    dl2.download_button(
        label=f"Export Complete 15-Year Master Repository ({len(repo_master_df):,} rows · CSV)",
        data=repo_master_df.to_csv(index=False).encode("utf-8"),
        file_name="all_indices_15y_worst_performers.csv",
        mime="text/csv",
        width="stretch",
    )

# === TAB 4: Calendar & Lag Attribution ===
with tab_cal:
    lab_key = st.selectbox(
        "Index Universe",
        options=[k for k, _, _, _ in TARGET_INDICES],
        format_func=lambda k: f"{INDICES[k].name} ({INDICES[k].index_ticker})",
        key="cal_lab_idx",
    )
    m_df = results[lab_key]["monthly_df"]

    if not m_df.empty:
        st.markdown(
            f'<div class="section-header">Monthly Return Tearsheet — {INDICES[lab_key].name} ({rebalance_label})</div>',
            unsafe_allow_html=True,
        )
        cal = m_df.copy()
        cal["Year"] = cal["exit_date"].dt.year
        cal["Month"] = cal["exit_date"].dt.month
        cal["Ret %"] = cal["strategy_ret"] * 100.0
        piv = cal.pivot_table(index="Year", columns="Month", values="Ret %", aggfunc="mean")
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        piv.columns = [month_names[m - 1] for m in piv.columns]
        piv["Annual"] = cal.groupby("Year")["strategy_ret"].apply(lambda s: ((1.0 + s).prod() - 1.0) * 100.0)

        fig_hm = px.imshow(
            piv.round(1),
            text_auto=".1f",
            color_continuous_scale=["#B91C1C", "#FCA5A5", "#F8FAFC", "#A7F3D0", "#047857"],
            color_continuous_midpoint=0.0,
            aspect="auto",
            labels=dict(color="Return (%)"),
        )
        fig_hm.update_layout(**PLOTLY_LAYOUT, height=max(320, len(piv) * 32 + 80))
        st.plotly_chart(fig_hm, width="stretch")

    st.markdown(
        f'<div class="section-header">Lag &amp; Execution Model Attribution — {INDICES[lab_key].name} ({period.upper()}, Bottom {top_n}, {cost_tag})</div>',
        unsafe_allow_html=True,
    )
    lab_idx, lab_const, lab_vol, _ = market_data[lab_key]
    lab_rows = []
    for label_m, code_m in MODE_OPTIONS.items():
        r_m = run_enhanced_monthly_strategy(
            lab_idx,
            lab_const,
            top_n_worst=top_n,
            weighting=weighting_val,
            rebalance_mode=code_m,
            only_index_up=only_index_up,
            cost_bps_per_rebal=float(cost_bps),
            dma_shield=shield_val,
            constituents_volume=lab_vol,
            selection_mode=selection_val,
            sector_closes=(nifty_sectors if lab_key == "NIFTY_50" else None),
            nwog_macro_zones=(nifty_nwog_zones if lab_key == "NIFTY_50" else None),
        )
        sm = r_m["strategy_metrics"]
        ew = r_m["ew_metrics"]
        lab_rows.append(
            {
                "Execution Model": label_m,
                "CAGR (%)": round(sm["cagr"] * 100, 2),
                "Alpha vs. EW (%)": round((sm["cagr"] - ew["cagr"]) * 100, 2),
                "Sharpe": round(sm["sharpe"], 2),
                "Max DD Abs": round(abs(sm["max_drawdown"]) * 100, 2),
                "Max DD (%)": round(sm["max_drawdown"] * 100, 2),
                "Positive Mo (%)": round(sm["win_months_pct"] * 100, 1),
            }
        )

    ew_ref = results[lab_key]["ew_metrics"]
    bm_ref = results[lab_key]["benchmark_metrics"]
    for ref_label, ref_m in [
        ("Equal-Weight Same-Stocks Baseline", ew_ref),
        (f"{INDICES[lab_key].name} Buy & Hold", bm_ref),
    ]:
        lab_rows.append(
            {
                "Execution Model": ref_label,
                "CAGR (%)": round(ref_m["cagr"] * 100, 2),
                "Alpha vs. EW (%)": round((ref_m["cagr"] - ew_ref["cagr"]) * 100, 2),
                "Sharpe": round(ref_m["sharpe"], 2),
                "Max DD Abs": round(abs(ref_m["max_drawdown"]) * 100, 2),
                "Max DD (%)": round(ref_m["max_drawdown"] * 100, 2),
                "Positive Mo (%)": round(ref_m["win_months_pct"] * 100, 1),
            }
        )

    lab_df = pd.DataFrame(lab_rows)
    lc1, lc2 = st.columns([1.15, 1.0])
    with lc1:
        fig_sc = px.scatter(
            lab_df,
            x="Max DD Abs",
            y="CAGR (%)",
            size="Sharpe",
            color="Sharpe",
            text="Execution Model",
            color_continuous_scale=["#94A3B8", "#2563EB", "#0F3D5E"],
            title="Risk-Return Frontier (Upper-Left = Higher Return, Lower Drawdown)",
            labels={"Max DD Abs": "Maximum Drawdown Magnitude (%)"},
        )
        fig_sc.update_traces(textposition="top center", textfont_size=10)
        fig_sc.update_layout(**PLOTLY_LAYOUT, height=420)
        st.plotly_chart(fig_sc, width="stretch")
    with lc2:
        st.dataframe(
            lab_df[["Execution Model", "CAGR (%)", "Alpha vs. EW (%)", "Sharpe", "Max DD (%)", "Positive Mo (%)"]]
            .style.map(_style_pct, subset=["Alpha vs. EW (%)"])
            .format(
                {
                    "CAGR (%)": "{:.2f}%",
                    "Alpha vs. EW (%)": "{:+.2f}%",
                    "Sharpe": "{:.2f}",
                    "Max DD (%)": "{:.2f}%",
                    "Positive Mo (%)": "{:.1f}%",
                }
            ),
            width="stretch",
            hide_index=True,
            height=420,
        )

# === TAB 5: Constituent Frequency ===
with tab_freq:
    st.markdown(
        '<div class="section-header">15-Year Constituent Frequency &amp; Realized Rebound Attribution</div>',
        unsafe_allow_html=True,
    )
    fq1, fq2, fq3 = st.columns([1.0, 1.4, 0.9])
    freq_key = fq1.selectbox(
        "Index Universe",
        options=["NIFTY_50", "SP_500", "NASDAQ_100"],
        format_func=lambda k: INDICES[k].name,
        key="freq_idx_sel",
    )
    freq_sel_mode = fq2.selectbox(
        "Selection Mode",
        options=[
            "Standard Bottom N (Raw 1M Drop)",
            "Volume Capitulation (Bottom 2N → Top N RelVol)",
        ],
        index=(0 if selection_val == "raw" else 1),
        key="freq_sel_mode",
    )
    use_cap_freq = freq_sel_mode.startswith("Volume Capitulation")
    freq_rank = fq3.selectbox(
        "Top N by RelVol" if use_cap_freq else "Rank Cutoff",
        options=[3, 5, 10],
        index=1,
        format_func=lambda r: (f"Top {r} of Bot {min(10, r * 2)}" if use_cap_freq else f"Bottom {r}"),
        key="freq_rk",
    )

    f_base = repo_master_df[repo_master_df["index_key"] == freq_key].copy()
    if "cap_rank" not in f_base.columns:
        f_base["cap_rank"] = f_base["rank"]
    if "rel_vol" not in f_base.columns:
        f_base["rel_vol"] = np.nan
    if use_cap_freq:
        f_pool = f_base[f_base["rank"] <= min(10, freq_rank * 2)].copy()
        f_pool["_rv_sort"] = f_pool["rel_vol"].fillna(-1.0)
        f_pool = f_pool.sort_values(["signal_month", "_rv_sort", "rank"], ascending=[True, False, True])
        f_pool["cap_rank"] = f_pool.groupby("signal_month").cumcount() + 1
        fsub = f_pool[f_pool["cap_rank"] <= freq_rank].drop(columns=["_rv_sort"]).copy()
    else:
        fsub = f_base[f_base["rank"] <= freq_rank].copy()

    agg = (
        fsub.groupby("ticker")
        .agg(
            appearances=("signal_month", "count"),
            avg_rel_vol=("rel_vol", "mean"),
            avg_drop=("signal_month_ret", "mean"),
            avg_0m=("ret_0m", "mean"),
            win_0m=("ret_0m", lambda s: (s.dropna() > 0).mean() if s.notna().any() else np.nan),
            avg_1m_lag=("ret_1m_lag", "mean"),
            avg_2m_lag=("ret_2m_lag", "mean"),
            avg_3m_hold=("ret_3m_hold", "mean"),
        )
        .reset_index()
        .sort_values("appearances", ascending=False)
    )

    top_freq = agg.head(15).copy()
    top_freq["Mean 0M Bounce (%)"] = (top_freq["avg_0m"] * 100).round(2)
    freq_tag = f"Volume Capitulation Top {freq_rank} of Bottom 10" if use_cap_freq else f"Standard Bottom {freq_rank}"
    fig_fq = px.bar(
        top_freq,
        x="ticker",
        y="appearances",
        color="Mean 0M Bounce (%)",
        color_continuous_scale=["#B91C1C", "#CBD5E1", "#047857"],
        color_continuous_midpoint=0.0,
        title=f"Most Frequent Monthly Laggards — {INDICES[freq_key].name} (15Y, {freq_tag})",
        labels={"ticker": "Constituent", "appearances": "Months Selected"},
    )
    fig_fq.update_layout(**PLOTLY_LAYOUT, height=350)
    st.plotly_chart(fig_fq, width="stretch")

    disp_agg = pd.DataFrame(
        {
            "Ticker": agg["ticker"],
            "Months Selected": agg["appearances"],
            "Mean RelVol": agg["avg_rel_vol"].round(2),
            "Mean Signal Drop": (agg["avg_drop"] * 100).round(2),
            "Mean 0M Return": (agg["avg_0m"] * 100).round(2),
            "0M Hit Rate": (agg["win_0m"] * 100).round(1),
            "Mean 1M Lag": (agg["avg_1m_lag"] * 100).round(2),
            "Mean 2M Lag": (agg["avg_2m_lag"] * 100).round(2),
            "Mean 3M Hold": (agg["avg_3m_hold"] * 100).round(2),
        }
    )
    st.dataframe(
        disp_agg.style.map(
            _style_pct, subset=["Mean Signal Drop", "Mean 0M Return", "Mean 1M Lag", "Mean 2M Lag", "Mean 3M Hold"]
        ).format(
            {
                "Mean RelVol": "{:.2f}×",
                "Mean Signal Drop": "{:+.2f}%",
                "Mean 0M Return": "{:+.2f}%",
                "0M Hit Rate": "{:.1f}%",
                "Mean 1M Lag": "{:+.2f}%",
                "Mean 2M Lag": "{:+.2f}%",
                "Mean 3M Hold": "{:+.2f}%",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
        height=440,
    )
