"""Core quantitative engine for Index-Constituent Divergence & Correlation analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.constituents import NIFTY_STOCK_TO_SECTOR
from src.nwog_macro import evaluate_nwog_macro_at_date

HORIZONS: Dict[str, int] = {
    "1W": 5,
    "2W": 10,
    "4W": 21,
    "2M": 42,
    "3M": 63,
    "6M": 126,
}

BEHAVIOR_ORDER: List[str] = ["Moved Up", "Consolidated", "Fell Down"]
CORR_REGIME_ORDER: List[str] = [
    "Inverse Corr",
    "Low / Moderate Corr",
    "High Positive Corr",
]


@dataclass(frozen=True)
class AnalysisConfig:
    """Parameters controlling event detection, classification, and correlation regimes."""

    event_window: int = 5
    index_up_threshold: float = 0.02
    index_down_threshold: float = -0.02
    stock_consolidation_band: float = 0.005
    corr_window: int = 20
    inverse_corr_threshold: float = -0.10
    high_corr_threshold: float = 0.60
    cooldown_days: int = 5


def classify_stock_behavior(ret: float, band: float) -> str:
    """Classify a constituent's return over the event window."""
    if pd.isna(ret):
        return "Unknown"
    if ret > band:
        return "Moved Up"
    if ret < -band:
        return "Fell Down"
    return "Consolidated"


def classify_corr_regime(corr: float, inv_thresh: float, high_thresh: float) -> str:
    """Classify rolling correlation into Inverse, Low/Moderate, or High Positive."""
    if pd.isna(corr):
        return "Unknown"
    if corr < inv_thresh:
        return "Inverse Corr"
    if corr > high_thresh:
        return "High Positive Corr"
    return "Low / Moderate Corr"


def detect_index_events(
    index_event_ret: pd.Series,
    up_threshold: float,
    down_threshold: float,
    cooldown_days: int,
) -> pd.DataFrame:
    """Detect non-overlapping Index Up and Index Down events."""
    events = []
    last_event_idx = -cooldown_days - 1

    for i, (dt, ret) in enumerate(index_event_ret.items()):
        if pd.isna(ret):
            continue
        if i - last_event_idx < cooldown_days:
            continue

        if ret >= up_threshold:
            events.append({"date": dt, "index_direction": "Index Up", "index_event_ret": float(ret)})
            last_event_idx = i
        elif ret <= down_threshold:
            events.append({"date": dt, "index_direction": "Index Down", "index_event_ret": float(ret)})
            last_event_idx = i

    return pd.DataFrame(events)


def build_event_panel(
    index_close: pd.Series,
    constituents_close: pd.DataFrame,
    config: AnalysisConfig,
) -> pd.DataFrame:
    """Build a long-format panel of all (event_date, constituent) observations and forward returns."""
    idx_event_ret = index_close.pct_change(config.event_window)
    stk_event_ret = constituents_close.pct_change(config.event_window)

    daily_idx_ret = index_close.pct_change()
    daily_stk_ret = constituents_close.pct_change()
    min_periods = max(10, config.corr_window // 2)
    rolling_corr = daily_stk_ret.rolling(config.corr_window, min_periods=min_periods).corr(
        daily_idx_ret
    )

    events_meta = detect_index_events(
        idx_event_ret,
        up_threshold=config.index_up_threshold,
        down_threshold=config.index_down_threshold,
        cooldown_days=config.cooldown_days,
    )
    if events_meta.empty:
        return pd.DataFrame()

    # Precompute forward returns for all horizons (strictly shift(-h))
    stk_fwd: Dict[str, pd.DataFrame] = {}
    idx_fwd: Dict[str, pd.Series] = {}
    for label, h in HORIZONS.items():
        stk_fwd[label] = constituents_close.shift(-h) / constituents_close - 1.0
        idx_fwd[label] = index_close.shift(-h) / index_close - 1.0

    rows: List[dict] = []
    tickers = list(constituents_close.columns)

    for _, ev in events_meta.iterrows():
        dt = ev["date"]
        idx_dir = ev["index_direction"]
        idx_ret = ev["index_event_ret"]

        stk_rets_at_dt = stk_event_ret.loc[dt]
        corrs_at_dt = rolling_corr.loc[dt]

        for ticker in tickers:
            s_ret = stk_rets_at_dt.get(ticker, np.nan)
            s_corr = corrs_at_dt.get(ticker, np.nan)
            if pd.isna(s_ret) or pd.isna(s_corr):
                continue

            row = {
                "date": dt,
                "index_direction": idx_dir,
                "index_event_ret": idx_ret,
                "ticker": ticker,
                "stock_event_ret": float(s_ret),
                "stock_behavior": classify_stock_behavior(
                    float(s_ret), config.stock_consolidation_band
                ),
                "rolling_corr": float(s_corr),
                "corr_regime": classify_corr_regime(
                    float(s_corr),
                    config.inverse_corr_threshold,
                    config.high_corr_threshold,
                ),
            }
            for label in HORIZONS:
                s_f = stk_fwd[label].loc[dt, ticker]
                i_f = idx_fwd[label].loc[dt]
                row[f"fwd_{label}"] = float(s_f) if pd.notna(s_f) else np.nan
                row[f"idx_fwd_{label}"] = float(i_f) if pd.notna(i_f) else np.nan
                row[f"alpha_{label}"] = (
                    float(s_f - i_f) if (pd.notna(s_f) and pd.notna(i_f)) else np.nan
                )
            rows.append(row)

    return pd.DataFrame(rows)


def _compute_group_horizon_stats(series_ret: pd.Series, series_alpha: pd.Series) -> dict:
    """Compute summary statistics for a single (group, horizon) slice."""
    valid_mask = series_ret.notna() & series_alpha.notna()
    r = series_ret[valid_mask].to_numpy(dtype=float)
    a = series_alpha[valid_mask].to_numpy(dtype=float)
    n = len(r)
    if n == 0:
        return {
            "n": 0,
            "mean_ret": np.nan,
            "median_ret": np.nan,
            "win_rate": np.nan,
            "mean_alpha": np.nan,
            "beat_index_rate": np.nan,
            "std_ret": np.nan,
            "return_risk_ratio": np.nan,
            "p_value": np.nan,
        }

    std_r = float(np.std(r, ddof=1)) if n > 1 else np.nan
    mean_r = float(np.mean(r))
    if n > 2 and std_r and std_r > 1e-12:
        _, p_val = stats.ttest_1samp(r, 0.0, alternative="two-sided")
        p_val = float(p_val)
    else:
        p_val = np.nan

    return {
        "n": int(n),
        "mean_ret": mean_r,
        "median_ret": float(np.median(r)),
        "win_rate": float(np.mean(r > 0.0)),
        "mean_alpha": float(np.mean(a)),
        "beat_index_rate": float(np.mean(a > 0.0)),
        "std_ret": std_r,
        "return_risk_ratio": float(mean_r / std_r) if (std_r and std_r > 1e-12) else np.nan,
        "p_value": p_val,
    }


def summarize_by_groups(events_df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Aggregate forward return and alpha statistics across all 6 horizons for arbitrary groupings."""
    if events_df.empty:
        return pd.DataFrame()

    records: List[dict] = []
    for keys, grp in events_df.groupby(group_cols, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for label in HORIZONS:
            stats_dict = _compute_group_horizon_stats(
                grp[f"fwd_{label}"], grp[f"alpha_{label}"]
            )
            records.append({**base, "horizon": label, **stats_dict})

    out = pd.DataFrame(records)
    if not out.empty:
        out["horizon"] = pd.Categorical(
            out["horizon"], categories=list(HORIZONS.keys()), ordered=True
        )
    return out


def compute_indicator_series(
    index_close: pd.Series,
    constituents_close: pd.DataFrame,
    config: AnalysisConfig,
) -> pd.DataFrame:
    """Compute daily Index-Constituent Divergence & Correlation indicator series."""
    idx_ret = index_close.pct_change(config.event_window)
    stk_ret = constituents_close.pct_change(config.event_window)

    daily_idx = index_close.pct_change()
    daily_stk = constituents_close.pct_change()
    min_periods = max(10, config.corr_window // 2)
    rolling_corr = daily_stk.rolling(config.corr_window, min_periods=min_periods).corr(daily_idx)

    valid_stk = stk_ret.notna()
    n_valid = valid_stk.sum(axis=1).replace(0, np.nan)

    pct_up = (stk_ret > config.stock_consolidation_band).sum(axis=1) / n_valid
    pct_down = (stk_ret < -config.stock_consolidation_band).sum(axis=1) / n_valid
    pct_flat = (
        (stk_ret >= -config.stock_consolidation_band)
        & (stk_ret <= config.stock_consolidation_band)
    ).sum(axis=1) / n_valid

    valid_corr = rolling_corr.notna()
    n_corr = valid_corr.sum(axis=1).replace(0, np.nan)
    avg_corr = rolling_corr.mean(axis=1)
    pct_inverse = (rolling_corr < config.inverse_corr_threshold).sum(axis=1) / n_corr
    pct_high_corr = (rolling_corr > config.high_corr_threshold).sum(axis=1) / n_corr

    # Breadth net score: % Up - % Down (ranges -1 to +1)
    net_breadth = pct_up - pct_down

    df = pd.DataFrame(
        {
            "index_close": index_close,
            "index_event_ret": idx_ret,
            "pct_moved_up": pct_up,
            "pct_consolidated": pct_flat,
            "pct_fell_down": pct_down,
            "net_breadth": net_breadth,
            "avg_rolling_corr": avg_corr,
            "pct_inverse_corr": pct_inverse,
            "pct_high_corr": pct_high_corr,
        },
        index=index_close.index,
    )
    return df.dropna(subset=["index_close"])


def scan_current_opportunities(
    index_close: pd.Series,
    constituents_close: pd.DataFrame,
    events_df: pd.DataFrame,
    config: AnalysisConfig,
) -> Tuple[dict, pd.DataFrame]:
    """Evaluate the latest market bar and match each stock against historical edge."""
    idx_ret_series = index_close.pct_change(config.event_window)
    stk_ret_df = constituents_close.pct_change(config.event_window)

    daily_idx = index_close.pct_change()
    daily_stk = constituents_close.pct_change()
    min_periods = max(10, config.corr_window // 2)
    rolling_corr = daily_stk.rolling(config.corr_window, min_periods=min_periods).corr(daily_idx)

    latest_dt = index_close.index[-1]
    latest_idx_ret = float(idx_ret_series.iloc[-1])

    if latest_idx_ret >= config.index_up_threshold:
        idx_regime = "Index Up"
    elif latest_idx_ret <= config.index_down_threshold:
        idx_regime = "Index Down"
    else:
        idx_regime = "Index Up" if latest_idx_ret >= 0 else "Index Down"

    latest_info = {
        "date": latest_dt,
        "index_close": float(index_close.iloc[-1]),
        "index_event_ret": latest_idx_ret,
        "triggered_up": latest_idx_ret >= config.index_up_threshold,
        "triggered_down": latest_idx_ret <= config.index_down_threshold,
        "reference_regime": idx_regime,
    }

    # Precompute historical lookup tables
    if not events_df.empty:
        detailed_stats = summarize_by_groups(
            events_df, ["index_direction", "stock_behavior", "corr_regime"]
        )
        fallback_stats = summarize_by_groups(
            events_df, ["index_direction", "stock_behavior"]
        )
    else:
        detailed_stats = pd.DataFrame()
        fallback_stats = pd.DataFrame()

    rows: List[dict] = []
    for ticker in constituents_close.columns:
        s_ret = stk_ret_df.loc[latest_dt, ticker]
        s_corr = rolling_corr.loc[latest_dt, ticker]
        if pd.isna(s_ret) or pd.isna(s_corr):
            continue

        behavior = classify_stock_behavior(float(s_ret), config.stock_consolidation_band)
        corr_reg = classify_corr_regime(
            float(s_corr), config.inverse_corr_threshold, config.high_corr_threshold
        )

        # Determine qualitative signal label
        if corr_reg == "Inverse Corr" or (
            (idx_regime == "Index Up" and behavior == "Fell Down")
            or (idx_regime == "Index Down" and behavior == "Moved Up")
        ):
            signal = "Inverse / Divergence"
        elif corr_reg == "High Positive Corr" and (
            (idx_regime == "Index Up" and behavior == "Moved Up")
            or (idx_regime == "Index Down" and behavior == "Fell Down")
        ):
            signal = "High-Corr Alignment"
        elif behavior == "Consolidated":
            signal = "Consolidation Watch"
        else:
            signal = "Neutral"

        row: dict = {
            "ticker": ticker,
            "last_price": float(constituents_close.loc[latest_dt, ticker]),
            "stock_event_ret": float(s_ret),
            "stock_behavior": behavior,
            "rolling_corr": float(s_corr),
            "corr_regime": corr_reg,
            "signal": signal,
        }

        # Attach historical win rate & mean return for key horizons
        best_horizon: Optional[str] = None
        best_score = -np.inf

        for label in HORIZONS:
            hist_match = pd.DataFrame()
            if not detailed_stats.empty:
                hist_match = detailed_stats[
                    (detailed_stats["index_direction"] == idx_regime)
                    & (detailed_stats["stock_behavior"] == behavior)
                    & (detailed_stats["corr_regime"] == corr_reg)
                    & (detailed_stats["horizon"] == label)
                    & (detailed_stats["n"] >= 10)
                ]
            if hist_match.empty and not fallback_stats.empty:
                hist_match = fallback_stats[
                    (fallback_stats["index_direction"] == idx_regime)
                    & (fallback_stats["stock_behavior"] == behavior)
                    & (fallback_stats["horizon"] == label)
                ]

            if not hist_match.empty:
                rec = hist_match.iloc[0]
                row[f"hist_mean_{label}"] = float(rec["mean_ret"])
                row[f"hist_win_{label}"] = float(rec["win_rate"])
                row[f"hist_alpha_{label}"] = float(rec["mean_alpha"])
                score = float(rec["mean_alpha"]) if pd.notna(rec["mean_alpha"]) else -np.inf
                if score > best_score:
                    best_score = score
                    best_horizon = label
            else:
                row[f"hist_mean_{label}"] = np.nan
                row[f"hist_win_{label}"] = np.nan
                row[f"hist_alpha_{label}"] = np.nan

        row["best_horizon"] = best_horizon or "-"
        row["best_hist_alpha"] = best_score if best_horizon else np.nan
        rows.append(row)

    scan_df = pd.DataFrame(rows)
    if not scan_df.empty:
        scan_df = scan_df.sort_values(by="best_hist_alpha", ascending=False, na_position="last")
    return latest_info, scan_df


def _compute_portfolio_metrics(monthly_returns: pd.Series) -> dict:
    """Compute CAGR, Total Return, Volatility, Sharpe, and Max Drawdown from monthly returns."""
    if monthly_returns.empty:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "win_months_pct": 0.0,
        }

    equity = (1.0 + monthly_returns).cumprod()
    total_ret = float(equity.iloc[-1] - 1.0)
    n_months = len(monthly_returns)
    years = n_months / 12.0
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    ann_vol = float(monthly_returns.std(ddof=1) * np.sqrt(12)) if n_months > 1 else 0.0
    ann_mean = float(monthly_returns.mean() * 12)
    sharpe = float(ann_mean / ann_vol) if ann_vol > 1e-12 else 0.0

    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(dd.min())
    win_pct = float((monthly_returns > 0).mean())

    return {
        "total_return": total_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_months_pct": win_pct,
    }


def run_monthly_contrarian_strategy(
    index_close: pd.Series,
    constituents_close: pd.DataFrame,
    min_index_up: float = 0.0,
    max_stock_ret: float = 0.0,
    top_n_worst: Optional[int] = None,
    idle_mode: str = "cash",
    hold_days: Optional[int] = None,
) -> dict:
    """Backtest buying constituent stocks that fell during a month when the index rose.

    At the end of each calendar month m-1 (i.e. start of month m):
      - Check if index return in month m-1 >= min_index_up.
      - Select constituents whose return in month m-1 <= max_stock_ret
        (optionally taking only the worst `top_n_worst` performers).
      - Record forward returns over 1W..6M and simulate a monthly-rebalanced portfolio.
      - If `hold_days` is provided (e.g. 10 for 2 weeks), exit after `hold_days` trading days
        and hold cash for the remainder of the month; otherwise hold until next month-end.
    """
    # Map each calendar month to its last available trading date
    month_periods = index_close.index.to_period("M")
    month_end_dates = (
        pd.Series(index_close.index, index=index_close.index)
        .groupby(month_periods)
        .last()
        .sort_values()
    )
    # Exclude the current incomplete/final month if we don't have a next month end yet
    rebalance_dates = list(month_end_dates.values)
    if len(rebalance_dates) < 3:
        return {
            "trades_df": pd.DataFrame(),
            "horizon_summary": pd.DataFrame(),
            "monthly_df": pd.DataFrame(),
            "strategy_metrics": _compute_portfolio_metrics(pd.Series(dtype=float)),
            "benchmark_metrics": _compute_portfolio_metrics(pd.Series(dtype=float)),
        }

    # Precompute daily-indexed forward returns for 1W..6M
    stk_fwd: Dict[str, pd.DataFrame] = {}
    idx_fwd: Dict[str, pd.Series] = {}
    for label, h in HORIZONS.items():
        stk_fwd[label] = constituents_close.shift(-h) / constituents_close - 1.0
        idx_fwd[label] = index_close.shift(-h) / index_close - 1.0

    trade_rows: List[dict] = []
    monthly_rows: List[dict] = []

    for i in range(1, len(rebalance_dates) - 1):
        prev_dt = pd.Timestamp(rebalance_dates[i - 1])
        entry_dt = pd.Timestamp(rebalance_dates[i])
        next_month_dt = pd.Timestamp(rebalance_dates[i + 1])

        if hold_days is not None and hold_days > 0:
            entry_pos = index_close.index.get_loc(entry_dt)
            exit_pos = min(entry_pos + hold_days, len(index_close) - 1)
            exit_dt = pd.Timestamp(index_close.index[exit_pos])
        else:
            exit_dt = next_month_dt

        prev_idx_ret = float(index_close.loc[entry_dt] / index_close.loc[prev_dt] - 1.0)
        next_idx_ret = float(index_close.loc[next_month_dt] / index_close.loc[entry_dt] - 1.0)
        hold_idx_ret = float(index_close.loc[exit_dt] / index_close.loc[entry_dt] - 1.0)

        prev_stk_rets = constituents_close.loc[entry_dt] / constituents_close.loc[prev_dt] - 1.0
        next_stk_rets = constituents_close.loc[exit_dt] / constituents_close.loc[entry_dt] - 1.0

        qualified = prev_idx_ret >= min_index_up
        selected_tickers: List[str] = []

        if qualified:
            fallen = prev_stk_rets[prev_stk_rets <= max_stock_ret].dropna().sort_values()
            if top_n_worst is not None and top_n_worst > 0:
                fallen = fallen.head(top_n_worst)
            selected_tickers = list(fallen.index)

            for ticker in selected_tickers:
                row = {
                    "entry_date": entry_dt,
                    "exit_date": exit_dt,
                    "ticker": ticker,
                    "prev_month_index_ret": prev_idx_ret,
                    "prev_month_stock_ret": float(fallen.loc[ticker]),
                    "next_month_stock_ret": float(next_stk_rets.get(ticker, np.nan)),
                    "next_month_index_ret": next_idx_ret,
                }
                for label in HORIZONS:
                    s_f = stk_fwd[label].loc[entry_dt, ticker]
                    i_f = idx_fwd[label].loc[entry_dt]
                    row[f"fwd_{label}"] = float(s_f) if pd.notna(s_f) else np.nan
                    row[f"alpha_{label}"] = (
                        float(s_f - i_f) if (pd.notna(s_f) and pd.notna(i_f)) else np.nan
                    )
                trade_rows.append(row)

        if selected_tickers:
            port_ret = float(next_stk_rets[selected_tickers].dropna().mean())
            active = True
        else:
            port_ret = (hold_idx_ret if hold_days else next_idx_ret) if idle_mode == "index" else 0.0
            active = False

        monthly_rows.append(
            {
                "entry_date": entry_dt,
                "exit_date": exit_dt,
                "prev_month_index_ret": prev_idx_ret,
                "qualified": qualified,
                "active_trade": active,
                "n_stocks": len(selected_tickers),
                "tickers": ", ".join(t.replace(".NS", "") for t in selected_tickers[:8])
                + ("..." if len(selected_tickers) > 8 else ""),
                "strategy_ret": port_ret,
                "benchmark_ret": next_idx_ret,
                "excess_ret": port_ret - next_idx_ret,
            }
        )

    trades_df = pd.DataFrame(trade_rows)
    monthly_df = pd.DataFrame(monthly_rows)

    horizon_records: List[dict] = []
    if not trades_df.empty:
        for label in HORIZONS:
            stats_dict = _compute_group_horizon_stats(
                trades_df[f"fwd_{label}"], trades_df[f"alpha_{label}"]
            )
            horizon_records.append({"horizon": label, **stats_dict})
    horizon_summary = pd.DataFrame(horizon_records)

    if not monthly_df.empty:
        monthly_df["strategy_equity"] = (1.0 + monthly_df["strategy_ret"]).cumprod()
        monthly_df["benchmark_equity"] = (1.0 + monthly_df["benchmark_ret"]).cumprod()
        strat_metrics = _compute_portfolio_metrics(monthly_df["strategy_ret"])
        bench_metrics = _compute_portfolio_metrics(monthly_df["benchmark_ret"])
    else:
        strat_metrics = _compute_portfolio_metrics(pd.Series(dtype=float))
        bench_metrics = _compute_portfolio_metrics(pd.Series(dtype=float))

    return {
        "trades_df": trades_df,
        "horizon_summary": horizon_summary,
        "monthly_df": monthly_df,
        "strategy_metrics": strat_metrics,
        "benchmark_metrics": bench_metrics,
    }


def _evaluate_regime_at_month(
    index_close: pd.Series,
    rebal_dates: list,
    i: int,
    sma50: pd.Series,
    sma200: pd.Series,
    dma_shield: str = "none",
) -> dict:
    """Evaluate router leg recommendation, DMA shield recommendation, and reasons at rebal_dates[i]."""
    entry_dt = pd.Timestamp(rebal_dates[i])
    prev_dt = pd.Timestamp(rebal_dates[i - 1])
    prior_1m = float(index_close.loc[entry_dt] / index_close.loc[prev_dt] - 1.0)

    # Count consecutive green months ending at i
    streak = 0
    j = i
    while j >= 1:
        r_j = float(index_close.loc[rebal_dates[j]] / index_close.loc[rebal_dates[j - 1]] - 1.0)
        if r_j > 0.0:
            streak += 1
            j -= 1
        else:
            break

    price = float(index_close.loc[entry_dt])
    s50 = float(sma50.loc[entry_dt]) if pd.notna(sma50.loc[entry_dt]) else price
    s200 = float(sma200.loc[entry_dt]) if pd.notna(sma200.loc[entry_dt]) else price
    below_50 = price < s50
    below_200 = price < s200

    # Router recommendation
    if streak >= 4:
        rec_leg = "CASH"
        rec_lag = None
        router_reason = (
            f"Index closed green for {streak} consecutive months — rally exhaustion; "
            f"historical 2M/blended returns turn negative, so pause to cash."
        )
    elif prior_1m <= -0.03:
        rec_leg = "0M Immediate"
        rec_lag = 0
        router_reason = (
            f"Prior month fell {prior_1m*100:+.2f}% (<= -3.0%) — sharp selloff creates fresh "
            f"panic dislocation; immediate 0M laggards snap back hardest."
        )
    elif prior_1m >= 0.03:
        rec_leg = "0M Immediate"
        rec_lag = 0
        router_reason = (
            f"Prior month rallied {prior_1m*100:+.2f}% (>= +3.0%) — strong breakout triggers "
            f"immediate catch-up in fresh 0M laggards."
        )
    else:
        rec_leg = "2M Delayed"
        rec_lag = 2
        router_reason = (
            f"Prior month moved {prior_1m*100:+.2f}% (quiet/sideways within ±3%) — no fresh panic; "
            f"2M delayed laggards lead on quarterly re-accumulation."
        )

    # DMA Risk Shield recommendation & applied multiplier
    if below_200:
        rec_shield = "50% Half Size (or 25% Bear Tier)"
        shield_reason = (
            f"Index ({price:,.0f}) is below both 50-DMA ({s50:,.0f}) and 200-DMA ({s200:,.0f}) — "
            f"bear regime with elevated crash risk; reduce exposure."
        )
    elif below_50:
        rec_shield = "50% Half Size"
        shield_reason = (
            f"Index ({price:,.0f}) closed below 50-DMA ({s50:,.0f}) — 61% of major crash months "
            f"started below 50-DMA; scale down to 50% to cut drawdown in half."
        )
    else:
        rec_shield = "100% Full Size"
        shield_reason = (
            f"Index ({price:,.0f}) is above 50-DMA ({s50:,.0f}) — healthy trend regime; "
            f"deploy full allocation."
        )

    if dma_shield == "50dma_half":
        applied_scale = 0.50 if below_50 else 1.0
    elif dma_shield == "3tier_100_50_25":
        applied_scale = 0.25 if below_200 else (0.50 if below_50 else 1.0)
    elif dma_shield == "50dma_cash":
        applied_scale = 0.0 if below_50 else 1.0
    else:
        applied_scale = 1.0

    return {
        "entry_date": entry_dt.strftime("%Y-%m-%d"),
        "entry_month": entry_dt.strftime("%Y-%m"),
        "prior_1m_ret": prior_1m,
        "green_streak": streak,
        "index_price": price,
        "sma50": s50,
        "sma200": s200,
        "below_50dma": below_50,
        "below_200dma": below_200,
        "recommended_leg": rec_leg,
        "recommended_lag": rec_lag,
        "router_reason": router_reason,
        "recommended_shield": rec_shield,
        "shield_reason": shield_reason,
        "applied_scale": applied_scale,
    }


def classify_sector_smt_at_date(
    stock_series: pd.Series,
    sector_series: pd.Series,
    dt: pd.Timestamp,
    half_win: int = 21,
) -> Tuple[str, str, bool, float]:
    """Classify 42D (21v21) Stock-vs-Sector SMT Divergence at `dt`.

    Returns:
        (smt_code, smt_label, smt_positive, weight_multiplier)
    """
    if stock_series is None or sector_series is None or dt not in stock_series.index:
        return "UNAVAILABLE", "N/A (No Sector Data)", False, 1.0
    pos = stock_series.index.get_loc(dt)
    if not isinstance(pos, (int, np.integer)) or pos < half_win * 2:
        return "UNAVAILABLE", "N/A (Insufficient History)", False, 1.0

    stk_w1 = stock_series.iloc[pos - half_win * 2 + 1 : pos - half_win + 1]
    stk_w2 = stock_series.iloc[pos - half_win + 1 : pos + 1]
    sec_w1 = sector_series.iloc[pos - half_win * 2 + 1 : pos - half_win + 1]
    sec_w2 = sector_series.iloc[pos - half_win + 1 : pos + 1]
    if stk_w1.isna().all() or stk_w2.isna().all() or sec_w1.isna().all() or sec_w2.isna().all():
        return "UNAVAILABLE", "N/A (Missing Data)", False, 1.0

    stk_ll = float(stk_w2.min()) < float(stk_w1.min())
    sec_ll = float(sec_w2.min()) < float(sec_w1.min())
    if (not stk_ll) and sec_ll:
        return "BULL_SMT", "Positive · Bullish SMT (Stock HL)", True, 1.50
    if stk_ll and sec_ll:
        return "DOUBLE_LL", "Positive · Sector Washout (Double LL)", True, 1.25
    if (not stk_ll) and (not sec_ll):
        return "DOUBLE_HL", "Neutral (Double HL)", False, 1.00
    return "ISOLATED_LL", "Caution · Isolated LL (Sector HL)", False, 0.50


def get_stock_sector_smt_info(
    ticker: str,
    dt: pd.Timestamp,
    constituents_close: pd.DataFrame,
    sector_closes: Optional[pd.DataFrame],
    half_win: int = 21,
) -> Tuple[str, str, str, bool, float]:
    """Return (sector_name, smt_code, smt_label, smt_positive, smt_mult) for `ticker` at `dt`."""
    sec = NIFTY_STOCK_TO_SECTOR.get(ticker)
    if sec is None or sector_closes is None or sector_closes.empty:
        return (sec or "—"), "UNAVAILABLE", "N/A (NIFTY 50 Only)", False, 1.0
    if sec not in sector_closes.columns:
        sec = "NIFTY" if "NIFTY" in sector_closes.columns else None
    if sec is None or ticker not in constituents_close.columns:
        return "—", "UNAVAILABLE", "N/A (No Sector Data)", False, 1.0

    sec_aligned = sector_closes[sec].reindex(constituents_close.index).ffill()
    code, label, is_pos, mult = classify_sector_smt_at_date(
        constituents_close[ticker], sec_aligned, dt, half_win=half_win
    )
    return sec, code, label, is_pos, mult


def _compute_rel_vol(constituents_volume: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Compute Relative Volume: 21-day avg volume / 126-day avg volume."""
    if constituents_volume is None or constituents_volume.empty:
        return None
    v = constituents_volume.replace(0, np.nan)
    return v.rolling(21, min_periods=10).mean() / v.rolling(126, min_periods=40).mean()


def _select_cohort_picks(
    candidates: pd.Series,
    rel_vol_at_dt: Optional[pd.Series],
    top_n: int,
    selection_mode: str,
) -> pd.Index:
    """Select Top N laggards using raw drop, Volume Capitulation, or Drop x RelVol."""
    if candidates.empty:
        return pd.Index([])
    if selection_mode == "raw" or rel_vol_at_dt is None:
        return candidates.sort_values().head(top_n).index

    rv = rel_vol_at_dt.reindex(candidates.index).dropna()
    common = candidates.index.intersection(rv.index)
    if len(common) < top_n:
        return candidates.sort_values().head(top_n).index

    c_sub = candidates.loc[common]
    rv_sub = rv.loc[common]

    if selection_mode == "vol_capitulation":
        pool_n = min(len(c_sub), max(top_n * 2, top_n + 3))
        pool = c_sub.sort_values().head(pool_n).index
        return rv_sub.loc[pool].sort_values(ascending=False).head(top_n).index
    if selection_mode == "drop_x_relvol":
        score = np.where(c_sub < 0.0, c_sub * rv_sub, c_sub / rv_sub.clip(lower=0.5))
        return pd.Series(score, index=c_sub.index).sort_values().head(top_n).index
    return c_sub.sort_values().head(top_n).index


def run_enhanced_monthly_strategy(
    index_close: pd.Series,
    constituents_close: pd.DataFrame,
    top_n_worst: int = 5,
    weighting: str = "equal",
    rebalance_mode: str = "1m",
    only_index_up: bool = False,
    cost_bps_per_rebal: float = 0.0,
    dma_shield: str = "none",
    constituents_volume: Optional[pd.DataFrame] = None,
    selection_mode: str = "raw",
    sector_closes: Optional[pd.DataFrame] = None,
    nwog_macro_zones: Optional[dict] = None,
) -> dict:
    """Monthly worst-performer strategy supporting Equal/Inverse-Vol weighting,
    static or dynamic lag/averaging modes, DMA risk shields, transaction costs,
    and Equal-Weight survivorship baseline.

    rebalance_mode options:
      - 'dynamic_router': Auto-routes between 0M (|1M|>=3%), 2M (|1M|<3%), and CASH (4+ green months)
      - '1m': Immediate 0M Lag, 1-month hold
      - '1m_lag': 1-Month Delayed entry
      - '2m_lag': 2-Month Delayed entry
      - '3m_staggered': All 3M Equal (1/3 each of 0M, 1M, 2M)
      - '0m_2m_blend': 50% 0M + 50% 2M (skip Month 2)
      - '0m_2m_avg': Buy 1x@0M, hold Mo2, Avg +1x@2M, exit@3M

    dma_shield options:
      - 'none': Always 100% invested
      - '50dma_half': 50% size when Index < 50-DMA
      - '3tier_100_50_25': 100% > 50-DMA, 50% between 50 & 200-DMA, 25% < 200-DMA
      - '50dma_cash': 0% cash when Index < 50-DMA
    """
    month_periods = index_close.index.to_period("M")
    month_ends = (
        pd.Series(index_close.index, index=index_close.index)
        .groupby(month_periods)
        .last()
        .sort_values()
    )
    rebal_dates = list(month_ends.values)
    vol20 = constituents_close.pct_change().rolling(20, min_periods=10).std()
    rel_vol_df = _compute_rel_vol(constituents_volume)
    sma50 = index_close.rolling(50, min_periods=30).mean()
    sma200 = index_close.rolling(200, min_periods=100).mean()

    stk_fwd: Dict[str, pd.DataFrame] = {}
    idx_fwd: Dict[str, pd.Series] = {}
    for label, h in HORIZONS.items():
        stk_fwd[label] = constituents_close.shift(-h) / constituents_close - 1.0
        idx_fwd[label] = index_close.shift(-h) / index_close - 1.0

    def _compute_weights(picks: pd.Index, dt: pd.Timestamp) -> pd.Series:
        if len(picks) == 0:
            return pd.Series(dtype=float)
        if weighting == "inv_vol":
            v = vol20.loc[dt].reindex(picks).replace(0, np.nan).dropna()
            if len(v) == len(picks):
                w = 1.0 / v
                return w / w.sum()
        elif weighting == "rel_vol" and rel_vol_df is not None and dt in rel_vol_df.index:
            rv = rel_vol_df.loc[dt].reindex(picks).replace(0, np.nan).dropna()
            if len(rv) == len(picks) and rv.sum() > 0:
                return rv / rv.sum()
        elif weighting in ("smt", "smt_relvol", "trifecta", "relvol_nwog"):
            if weighting == "relvol_nwog":
                mults = pd.Series(1.0, index=picks, dtype=float)
            else:
                mults = pd.Series(
                    [get_stock_sector_smt_info(tk, dt, constituents_close, sector_closes)[4] for tk in picks],
                    index=picks,
                    dtype=float,
                )
            if weighting in ("trifecta", "relvol_nwog") and nwog_macro_zones:
                nw_mults = pd.Series(
                    [
                        evaluate_nwog_macro_at_date(
                            tk, dt, float(constituents_close.loc[dt, tk]), nwog_macro_zones
                        )[3]
                        for tk in picks
                    ],
                    index=picks,
                    dtype=float,
                )
                mults = mults * nw_mults
            if weighting in ("smt_relvol", "trifecta", "relvol_nwog") and rel_vol_df is not None and dt in rel_vol_df.index:
                rv = rel_vol_df.loc[dt].reindex(picks).replace(0, np.nan)
                if rv.notna().all() and (rv > 0).all():
                    mults = mults * rv
            if mults.sum() > 0:
                return mults / mults.sum()
        return pd.Series(1.0 / len(picks), index=picks)

    n_rebal = len(rebal_dates)
    cohort_info: Dict[int, dict] = {}
    for i in range(1, n_rebal - 1):
        prev_dt = pd.Timestamp(rebal_dates[i - 1])
        entry_dt = pd.Timestamp(rebal_dates[i])
        prev_idx_ret = float(index_close.loc[entry_dt] / index_close.loc[prev_dt] - 1.0)
        prev_stk_rets = (
            constituents_close.loc[entry_dt] / constituents_close.loc[prev_dt] - 1.0
        ).dropna()

        qualified = (prev_idx_ret >= 0.0) if only_index_up else True
        if qualified:
            candidates = prev_stk_rets[prev_stk_rets <= 0.0] if only_index_up else prev_stk_rets
            rv_at_dt = (
                rel_vol_df.loc[entry_dt]
                if (rel_vol_df is not None and entry_dt in rel_vol_df.index)
                else None
            )
            picks = _select_cohort_picks(candidates, rv_at_dt, top_n_worst, selection_mode)
            w = _compute_weights(picks, entry_dt)
        else:
            picks = pd.Index([])
            w = pd.Series(dtype=float)

        cohort_info[i] = {
            "picks": picks,
            "weights": w,
            "prev_stk_rets": prev_stk_rets,
            "prev_idx_ret": prev_idx_ret,
            "entry_dt": entry_dt,
        }

    mode_specs = {
        "dynamic_router": (None, 1.0, 3),
        "1m": ([(0, 1.0)], 1.0, 1),
        "1m_lag": ([(1, 1.0)], 1.0, 2),
        "2m_lag": ([(2, 1.0)], 1.0, 3),
        "3m_staggered": ([(0, 1 / 3), (1, 1 / 3), (2, 1 / 3)], 1 / 3, 3),
        "0m_2m_blend": ([(0, 0.5), (2, 0.5)], 1.0, 3),
        "0m_2m_avg": ([(0, 0.25), (1, 0.25), (2, 0.50)], 0.5, 3),
    }
    static_lag_weights, turnover_factor, start_i = mode_specs.get(rebalance_mode, ([(0, 1.0)], 1.0, 1))
    base_monthly_cost = (cost_bps_per_rebal / 10000.0) * turnover_factor

    monthly_rows: List[dict] = []
    trade_rows: List[dict] = []

    for i in range(start_i, n_rebal - 1):
        entry_dt = pd.Timestamp(rebal_dates[i])
        exit_dt = pd.Timestamp(rebal_dates[i + 1])

        regime = _evaluate_regime_at_month(index_close, rebal_dates, i, sma50, sma200, dma_shield)
        scale = regime["applied_scale"]

        if rebalance_mode == "dynamic_router":
            if regime["recommended_lag"] is None:
                active_lag_weights = []
                used_leg_label = "CASH (4+ Green)"
            else:
                active_lag_weights = [(regime["recommended_lag"], 1.0)]
                used_leg_label = regime["recommended_leg"]
        else:
            active_lag_weights = static_lag_weights
            used_leg_label = rebalance_mode

        next_idx_ret = float(index_close.loc[exit_dt] / index_close.loc[entry_dt] - 1.0)
        next_stk_rets = (
            constituents_close.loc[exit_dt] / constituents_close.loc[entry_dt] - 1.0
        ).dropna()
        ew_ret = float(next_stk_rets.mean()) if not next_stk_rets.empty else 0.0

        port_ret = 0.0
        active_tickers: List[str] = []
        any_active = False

        if scale > 0.0:
            for lag_m, cohort_w in active_lag_weights:
                c = cohort_info[i - lag_m]
                t_picks, t_w = c["picks"], c["weights"]
                if len(t_picks) > 0:
                    valid_r = next_stk_rets.reindex(t_w.index).dropna()
                    if not valid_r.empty:
                        norm_w = t_w.reindex(valid_r.index)
                        norm_w = norm_w / norm_w.sum()
                        port_ret += scale * cohort_w * float((valid_r * norm_w).sum())
                        any_active = True
                        active_tickers.extend(
                            f"{t.replace('.NS', '')}({lag_m}M)"
                            if len(active_lag_weights) > 1
                            else t.replace(".NS", "")
                            for t in valid_r.index
                        )

        if any_active and base_monthly_cost > 0:
            port_ret -= scale * base_monthly_cost

        if active_lag_weights and scale > 0.0:
            primary_lag = active_lag_weights[0][0]
            prim = cohort_info[i - primary_lag]
            for ticker in prim["picks"]:
                t_row = {
                    "entry_date": entry_dt,
                    "exit_date": exit_dt,
                    "ticker": ticker,
                    "weight": float(prim["weights"].loc[ticker]) * scale,
                    "prev_month_ret": float(prim["prev_stk_rets"].loc[ticker]),
                    "held_1m_ret": float(next_stk_rets.get(ticker, np.nan)),
                    "index_1m_ret": next_idx_ret,
                }
                for label in HORIZONS:
                    s_f = stk_fwd[label].loc[entry_dt, ticker]
                    i_f = idx_fwd[label].loc[entry_dt]
                    t_row[f"fwd_{label}"] = float(s_f) if pd.notna(s_f) else np.nan
                    t_row[f"alpha_{label}"] = (
                        float(s_f - i_f) if (pd.notna(s_f) and pd.notna(i_f)) else np.nan
                    )
                trade_rows.append(t_row)

        effective_exposure = scale if (any_active and active_lag_weights) else 0.0
        monthly_rows.append(
            {
                "entry_date": entry_dt,
                "exit_date": exit_dt,
                "entry_month": regime["entry_month"],
                "prev_month_index_ret": regime["prior_1m_ret"],
                "green_streak": regime["green_streak"],
                "below_50dma": regime["below_50dma"],
                "recommended_leg": regime["recommended_leg"],
                "router_reason": regime["router_reason"],
                "recommended_shield": regime["recommended_shield"],
                "shield_reason": regime["shield_reason"],
                "used_leg": used_leg_label,
                "applied_exposure": effective_exposure,
                "n_stocks": len(active_tickers),
                "tickers": ", ".join(active_tickers[:10])
                + ("..." if len(active_tickers) > 10 else ""),
                "strategy_ret": port_ret,
                "ew_ret": ew_ret,
                "benchmark_ret": next_idx_ret,
                "excess_ret": port_ret - next_idx_ret,
                "excess_vs_ew": port_ret - ew_ret,
            }
        )

    monthly_df = pd.DataFrame(monthly_rows)
    trades_df = pd.DataFrame(trade_rows)

    if not monthly_df.empty:
        monthly_df["strategy_equity"] = (1.0 + monthly_df["strategy_ret"]).cumprod()
        monthly_df["ew_equity"] = (1.0 + monthly_df["ew_ret"]).cumprod()
        monthly_df["benchmark_equity"] = (1.0 + monthly_df["benchmark_ret"]).cumprod()
        monthly_df["strategy_dd"] = (
            monthly_df["strategy_equity"] / monthly_df["strategy_equity"].cummax() - 1.0
        )
        monthly_df["benchmark_dd"] = (
            monthly_df["benchmark_equity"] / monthly_df["benchmark_equity"].cummax() - 1.0
        )
        strat_metrics = _compute_portfolio_metrics(monthly_df["strategy_ret"])
        ew_metrics = _compute_portfolio_metrics(monthly_df["ew_ret"])
        bench_metrics = _compute_portfolio_metrics(monthly_df["benchmark_ret"])
    else:
        strat_metrics = _compute_portfolio_metrics(pd.Series(dtype=float))
        ew_metrics = _compute_portfolio_metrics(pd.Series(dtype=float))
        bench_metrics = _compute_portfolio_metrics(pd.Series(dtype=float))

    horizon_records = []
    if not trades_df.empty:
        for label in HORIZONS:
            s_dict = _compute_group_horizon_stats(trades_df[f"fwd_{label}"], trades_df[f"alpha_{label}"])
            horizon_records.append({"horizon": label, **s_dict})
    horizon_summary = pd.DataFrame(horizon_records)

    # Current active 0M, 1M-delayed, 2M-delayed picks, live regime advisory, and MTD watchlist
    current_picks_df = pd.DataFrame()
    delayed_1m_picks_df = pd.DataFrame()
    delayed_2m_picks_df = pd.DataFrame()
    active_strategy_basket_df = pd.DataFrame()
    mtd_watchlist_df = pd.DataFrame()
    mtd_all_df = pd.DataFrame()
    live_regime: dict = {}

    if n_rebal >= 5:
        prev_end = pd.Timestamp(rebal_dates[-3])
        last_end = pd.Timestamp(rebal_dates[-2])
        latest_dt = pd.Timestamp(rebal_dates[-1])

        live_regime = _evaluate_regime_at_month(
            index_close, rebal_dates, n_rebal - 2, sma50, sma200, dma_shield
        )
        live_scale = live_regime["applied_scale"]

        prev_m_rets = (constituents_close.loc[last_end] / constituents_close.loc[prev_end] - 1.0).dropna()
        mtd_rets = (constituents_close.loc[latest_dt] / constituents_close.loc[last_end] - 1.0).dropna()

        def _make_lag_df(lag_m: int) -> pd.DataFrame:
            sig_start = pd.Timestamp(rebal_dates[-3 - lag_m])
            sig_end = pd.Timestamp(rebal_dates[-2 - lag_m])
            s_rets = (constituents_close.loc[sig_end] / constituents_close.loc[sig_start] - 1.0).dropna()
            rv_sig = (
                rel_vol_df.loc[sig_end]
                if (rel_vol_df is not None and sig_end in rel_vol_df.index)
                else None
            )
            s_picks = _select_cohort_picks(s_rets, rv_sig, top_n_worst, selection_mode)
            s_w = _compute_weights(s_picks, last_end)
            rv_vals = (
                rv_sig.reindex(s_picks).values
                if rv_sig is not None
                else np.full(len(s_picks), np.nan)
            )
            smt_infos = [
                get_stock_sector_smt_info(tk, last_end, constituents_close, sector_closes)
                for tk in s_picks
            ]
            nw_infos = [
                evaluate_nwog_macro_at_date(
                    tk, last_end, float(constituents_close.loc[last_end, tk]), nwog_macro_zones
                )
                for tk in s_picks
            ]
            return pd.DataFrame(
                {
                    "ticker": s_picks,
                    "leg": f"{lag_m}M",
                    "signal_month": sig_end.strftime("%Y-%m"),
                    "entry_date": last_end.strftime("%Y-%m-%d"),
                    "latest_date": latest_dt.strftime("%Y-%m-%d"),
                    "sector": [x[0] for x in smt_infos],
                    "smt_code": [x[1] for x in smt_infos],
                    "smt_label": [x[2] for x in smt_infos],
                    "smt_positive": [x[3] for x in smt_infos],
                    "smt_mult": [x[4] for x in smt_infos],
                    "nwog_code": [x[0] for x in nw_infos],
                    "nwog_label": [x[1] for x in nw_infos],
                    "nwog_pure_bull": [x[2] for x in nw_infos],
                    "nwog_mult": [x[3] for x in nw_infos],
                    "nwog_zone": [x[4] for x in nw_infos],
                    "signal_month_drop": s_rets.reindex(s_picks).values,
                    "prior_month_ret": prev_m_rets.reindex(s_picks).values,
                    "mtd_ret": mtd_rets.reindex(s_picks).values,
                    "rel_vol": rv_vals,
                    "vol_20d": (vol20.loc[last_end].reindex(s_picks) * np.sqrt(252)).values,
                    "weight": s_w.reindex(s_picks).values,
                    "last_price": constituents_close.loc[latest_dt].reindex(s_picks).values,
                }
            )

        current_picks_df = _make_lag_df(0)
        delayed_1m_picks_df = _make_lag_df(1)
        delayed_2m_picks_df = _make_lag_df(2)

        if rebalance_mode == "dynamic_router":
            live_legs = (
                []
                if live_regime["recommended_lag"] is None
                else [(live_regime["recommended_lag"], 1.0)]
            )
        else:
            live_legs = static_lag_weights

        leg_map = {0: current_picks_df, 1: delayed_1m_picks_df, 2: delayed_2m_picks_df}
        merged_rows = []
        if live_scale > 0.0:
            for lag_m, cohort_w in live_legs:
                df_l = leg_map[lag_m].copy()
                df_l["portfolio_weight"] = df_l["weight"] * cohort_w * live_scale
                merged_rows.append(df_l)
        if merged_rows:
            comb = pd.concat(merged_rows, ignore_index=True)
            active_strategy_basket_df = (
                comb.groupby("ticker", as_index=False)
                .agg(
                    legs=("leg", lambda s: " + ".join(dict.fromkeys(s))),
                    sector=("sector", "first"),
                    smt_code=("smt_code", "first"),
                    smt_label=("smt_label", "first"),
                    smt_positive=("smt_positive", "first"),
                    smt_mult=("smt_mult", "first"),
                    nwog_code=("nwog_code", "first"),
                    nwog_label=("nwog_label", "first"),
                    nwog_pure_bull=("nwog_pure_bull", "first"),
                    nwog_mult=("nwog_mult", "first"),
                    nwog_zone=("nwog_zone", "first"),
                    portfolio_weight=("portfolio_weight", "sum"),
                    last_price=("last_price", "first"),
                    rel_vol=("rel_vol", "first"),
                    prior_month_ret=("prior_month_ret", "first"),
                    mtd_ret=("mtd_ret", "first"),
                    entry_date=("entry_date", "first"),
                    latest_date=("latest_date", "first"),
                )
                .sort_values("portfolio_weight", ascending=False)
            )

        rv_latest = (
            rel_vol_df.loc[latest_dt]
            if (rel_vol_df is not None and latest_dt in rel_vol_df.index)
            else None
        )
        mtd_picks = _select_cohort_picks(mtd_rets, rv_latest, top_n_worst, selection_mode)
        mtd_w = _compute_weights(mtd_picks, latest_dt)
        mtd_rv_vals = (
            rv_latest.reindex(mtd_picks).values
            if rv_latest is not None
            else np.full(len(mtd_picks), np.nan)
        )
        mtd_watchlist_df = pd.DataFrame(
            {
                "ticker": mtd_picks,
                "as_of": latest_dt.strftime("%Y-%m-%d"),
                "mtd_ret": mtd_rets.reindex(mtd_picks).values,
                "prior_month_ret": prev_m_rets.reindex(mtd_picks).values,
                "rel_vol": mtd_rv_vals,
                "vol_20d": (vol20.loc[latest_dt].reindex(mtd_picks) * np.sqrt(252)).values,
                "suggested_weight": mtd_w.reindex(mtd_picks).values,
                "last_price": constituents_close.loc[latest_dt].reindex(mtd_picks).values,
            }
        )

        # Full current-month (MTD) movers table for live tracking of worst losers & best gainers
        mtd_sorted = mtd_rets.sort_values(ascending=True)
        all_tks = mtd_sorted.index
        n_all = len(all_tks)
        if n_all > 0:
            volcap_proj_picks = set(
                _select_cohort_picks(mtd_rets, rv_latest, top_n_worst, "vol_capitulation")
            )
            all_rv_vals = (
                rv_latest.reindex(all_tks).values
                if rv_latest is not None
                else np.full(n_all, np.nan)
            )
            all_smt_infos = [
                get_stock_sector_smt_info(tk, latest_dt, constituents_close, sector_closes)
                for tk in all_tks
            ]
            all_nw_infos = [
                evaluate_nwog_macro_at_date(
                    tk, latest_dt, float(constituents_close.loc[latest_dt, tk]), nwog_macro_zones
                )
                for tk in all_tks
            ]
            mtd_all_df = pd.DataFrame(
                {
                    "ticker": all_tks,
                    "month_label": latest_dt.strftime("%Y-%m"),
                    "base_date": last_end.strftime("%Y-%m-%d"),
                    "as_of": latest_dt.strftime("%Y-%m-%d"),
                    "loser_rank": np.arange(1, n_all + 1, dtype=int),
                    "gainer_rank": np.arange(n_all, 0, -1, dtype=int),
                    "sector": [x[0] for x in all_smt_infos],
                    "smt_code": [x[1] for x in all_smt_infos],
                    "smt_label": [x[2] for x in all_smt_infos],
                    "smt_positive": [x[3] for x in all_smt_infos],
                    "nwog_code": [x[0] for x in all_nw_infos],
                    "nwog_label": [x[1] for x in all_nw_infos],
                    "nwog_pure_bull": [x[2] for x in all_nw_infos],
                    "nwog_zone": [x[4] for x in all_nw_infos],
                    "last_price": constituents_close.loc[latest_dt].reindex(all_tks).values,
                    "mtd_ret": mtd_sorted.values,
                    "prior_month_ret": prev_m_rets.reindex(all_tks).values,
                    "rel_vol": all_rv_vals,
                    "in_projected_volcap": [tk in volcap_proj_picks for tk in all_tks],
                }
            )

    return {
        "monthly_df": monthly_df,
        "trades_df": trades_df,
        "horizon_summary": horizon_summary,
        "strategy_metrics": strat_metrics,
        "ew_metrics": ew_metrics,
        "benchmark_metrics": bench_metrics,
        "live_regime": live_regime,
        "current_picks_df": current_picks_df,
        "delayed_1m_picks_df": delayed_1m_picks_df,
        "delayed_2m_picks_df": delayed_2m_picks_df,
        "active_strategy_basket_df": active_strategy_basket_df,
        "mtd_watchlist_df": mtd_watchlist_df,
        "mtd_all_df": mtd_all_df,
    }


def get_historical_month_basket(
    index_close: pd.Series,
    constituents_close: pd.DataFrame,
    entry_month: str,
    top_n_worst: int = 5,
    weighting: str = "equal",
    rebalance_mode: str = "dynamic_router",
    only_index_up: bool = False,
    dma_shield: str = "50dma_half",
    constituents_volume: Optional[pd.DataFrame] = None,
    selection_mode: str = "raw",
    sector_closes: Optional[pd.DataFrame] = None,
    nwog_macro_zones: Optional[dict] = None,
) -> Tuple[dict, pd.DataFrame]:
    """Reconstruct the exact portfolio basket and regime advisory for any historical month."""
    month_periods = index_close.index.to_period("M")
    month_ends = (
        pd.Series(index_close.index, index=index_close.index)
        .groupby(month_periods)
        .last()
        .sort_values()
    )
    rebal = list(month_ends.values)
    month_strs = [pd.Timestamp(d).strftime("%Y-%m") for d in rebal]

    if entry_month not in month_strs:
        return {}, pd.DataFrame()

    i = month_strs.index(entry_month)
    if i < 3 or i >= len(rebal) - 1:
        return {}, pd.DataFrame()

    vol20 = constituents_close.pct_change().rolling(20, min_periods=10).std()
    rel_vol_df = _compute_rel_vol(constituents_volume)
    sma50 = index_close.rolling(50, min_periods=30).mean()
    sma200 = index_close.rolling(200, min_periods=100).mean()

    regime = _evaluate_regime_at_month(index_close, rebal, i, sma50, sma200, dma_shield)
    scale = regime["applied_scale"]

    entry_dt = pd.Timestamp(rebal[i])
    exit_dt = pd.Timestamp(rebal[i + 1])

    next_stk_rets = (constituents_close.loc[exit_dt] / constituents_close.loc[entry_dt] - 1.0).dropna()
    idx_ret = float(index_close.loc[exit_dt] / index_close.loc[entry_dt] - 1.0)
    ew_ret = float(next_stk_rets.mean()) if not next_stk_rets.empty else 0.0

    mode_specs = {
        "1m": [(0, 1.0)],
        "1m_lag": [(1, 1.0)],
        "2m_lag": [(2, 1.0)],
        "3m_staggered": [(0, 1 / 3), (1, 1 / 3), (2, 1 / 3)],
        "0m_2m_blend": [(0, 0.5), (2, 0.5)],
        "0m_2m_avg": [(0, 0.25), (1, 0.25), (2, 0.50)],
    }
    if rebalance_mode == "dynamic_router":
        lag_weights = [] if regime["recommended_lag"] is None else [(regime["recommended_lag"], 1.0)]
    else:
        lag_weights = mode_specs.get(rebalance_mode, [(0, 1.0)])

    rows: List[dict] = []
    if scale > 0.0:
        for lag_m, cohort_w in lag_weights:
            sig_start = pd.Timestamp(rebal[i - 1 - lag_m])
            sig_end = pd.Timestamp(rebal[i - lag_m])
            sig_idx_ret = float(index_close.loc[sig_end] / index_close.loc[sig_start] - 1.0)
            if only_index_up and sig_idx_ret < 0.0:
                continue

            sig_stk_rets = (constituents_close.loc[sig_end] / constituents_close.loc[sig_start] - 1.0).dropna()
            candidates = sig_stk_rets[sig_stk_rets <= 0.0] if only_index_up else sig_stk_rets
            rv_sig = (
                rel_vol_df.loc[sig_end]
                if (rel_vol_df is not None and sig_end in rel_vol_df.index)
                else None
            )
            picks = _select_cohort_picks(candidates, rv_sig, top_n_worst, selection_mode)
            if len(picks) == 0:
                continue

            if weighting == "inv_vol":
                v = vol20.loc[sig_end].reindex(picks).replace(0, np.nan).dropna()
                w = (1.0 / v) / (1.0 / v).sum() if len(v) == len(picks) else pd.Series(1.0 / len(picks), index=picks)
            elif weighting == "rel_vol" and rv_sig is not None:
                rv_p = rv_sig.reindex(picks).replace(0, np.nan).dropna()
                w = (rv_p / rv_p.sum()) if (len(rv_p) == len(picks) and rv_p.sum() > 0) else pd.Series(1.0 / len(picks), index=picks)
            elif weighting in ("smt", "smt_relvol", "trifecta", "relvol_nwog"):
                if weighting == "relvol_nwog":
                    mults = pd.Series(1.0, index=picks, dtype=float)
                else:
                    mults = pd.Series(
                        [get_stock_sector_smt_info(tk, entry_dt, constituents_close, sector_closes)[4] for tk in picks],
                        index=picks,
                        dtype=float,
                    )
                if weighting in ("trifecta", "relvol_nwog") and nwog_macro_zones:
                    nw_mults = pd.Series(
                        [
                            evaluate_nwog_macro_at_date(
                                tk, entry_dt, float(constituents_close.loc[entry_dt, tk]), nwog_macro_zones
                            )[3]
                            for tk in picks
                        ],
                        index=picks,
                        dtype=float,
                    )
                    mults = mults * nw_mults
                if weighting in ("smt_relvol", "trifecta", "relvol_nwog") and rv_sig is not None:
                    rv_p = rv_sig.reindex(picks).replace(0, np.nan)
                    if rv_p.notna().all() and (rv_p > 0).all():
                        mults = mults * rv_p
                w = (mults / mults.sum()) if mults.sum() > 0 else pd.Series(1.0 / len(picks), index=picks)
            else:
                w = pd.Series(1.0 / len(picks), index=picks)

            for ticker in picks:
                p_entry = float(constituents_close.loc[entry_dt, ticker])
                p_exit = float(constituents_close.loc[exit_dt, ticker]) if pd.notna(constituents_close.loc[exit_dt, ticker]) else np.nan
                held_r = float(next_stk_rets.get(ticker, np.nan))
                pw = float(w.loc[ticker]) * cohort_w * scale
                rv_val = float(rv_sig.get(ticker, np.nan)) if rv_sig is not None else np.nan
                sec_n, smt_c, smt_l, smt_pos, smt_m = get_stock_sector_smt_info(
                    ticker, entry_dt, constituents_close, sector_closes
                )
                nw_c, nw_l, nw_pb, nw_m, nw_z = evaluate_nwog_macro_at_date(
                    ticker, entry_dt, p_entry, nwog_macro_zones
                )
                rows.append(
                    {
                        "ticker": ticker,
                        "leg": f"{lag_m}M",
                        "signal_month": sig_end.strftime("%Y-%m"),
                        "sector": sec_n,
                        "smt_code": smt_c,
                        "smt_label": smt_l,
                        "smt_positive": smt_pos,
                        "smt_mult": smt_m,
                        "nwog_code": nw_c,
                        "nwog_label": nw_l,
                        "nwog_pure_bull": nw_pb,
                        "nwog_mult": nw_m,
                        "nwog_zone": nw_z,
                        "signal_drop": float(sig_stk_rets.loc[ticker]),
                        "rel_vol": rv_val,
                        "entry_price": p_entry,
                        "exit_price": p_exit,
                        "portfolio_weight": pw,
                        "held_ret": held_r,
                        "contribution": pw * held_r if pd.notna(held_r) else 0.0,
                    }
                )

    basket_df = pd.DataFrame(rows)
    port_ret = float(basket_df["contribution"].sum()) if not basket_df.empty else 0.0
    meta = {
        **regime,
        "exit_date": exit_dt.strftime("%Y-%m-%d"),
        "portfolio_ret": port_ret,
        "ew_ret": ew_ret,
        "index_ret": idx_ret,
        "excess_vs_index": port_ret - idx_ret,
        "excess_vs_ew": port_ret - ew_ret,
        "n_positions": len(basket_df),
        "cash_weight": max(0.0, 1.0 - (float(basket_df["portfolio_weight"].sum()) if not basket_df.empty else 0.0)),
    }
    return meta, basket_df
