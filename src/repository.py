"""15-Year Month-Wise Worst-Performers Stock Repository builder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.constituents import INDICES, fetch_index_and_constituents

REPO_DIR = Path(__file__).resolve().parent.parent / "repository"


def build_monthly_worst_repository(
    index_key: str,
    index_close: pd.Series,
    constituents_close: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Build a complete month-by-month repository of worst-performing stocks
    with their 0M (immediate), 1M-delayed, 2M-delayed, and 3M-hold performance.
    """
    month_periods = index_close.index.to_period("M")
    month_ends = (
        pd.Series(index_close.index, index=index_close.index)
        .groupby(month_periods)
        .last()
        .sort_values()
    )
    rebal = list(month_ends.values)
    n_rebal = len(rebal)
    index_name = INDICES[index_key].name

    rows: List[dict] = []
    # Loop over every completed signal month (rebal[i-1] -> rebal[i])
    for i in range(1, n_rebal):
        prev_dt = pd.Timestamp(rebal[i - 1])
        sig_dt = pd.Timestamp(rebal[i])

        sig_idx_ret = float(index_close.loc[sig_dt] / index_close.loc[prev_dt] - 1.0)
        sig_stk_rets = (
            constituents_close.loc[sig_dt] / constituents_close.loc[prev_dt] - 1.0
        ).dropna()
        worst = sig_stk_rets.sort_values().head(top_n)

        # Future month-end dates if available
        dt_1 = pd.Timestamp(rebal[i + 1]) if (i + 1) < n_rebal else None
        dt_2 = pd.Timestamp(rebal[i + 2]) if (i + 2) < n_rebal else None
        dt_3 = pd.Timestamp(rebal[i + 3]) if (i + 3) < n_rebal else None

        idx_0m = float(index_close.loc[dt_1] / index_close.loc[sig_dt] - 1.0) if dt_1 is not None else np.nan
        idx_1m = float(index_close.loc[dt_2] / index_close.loc[dt_1] - 1.0) if (dt_1 is not None and dt_2 is not None) else np.nan
        idx_2m = float(index_close.loc[dt_3] / index_close.loc[dt_2] - 1.0) if (dt_2 is not None and dt_3 is not None) else np.nan
        idx_3m_hold = float(index_close.loc[dt_3] / index_close.loc[sig_dt] - 1.0) if dt_3 is not None else np.nan

        for rank, (ticker, sig_ret) in enumerate(worst.items(), start=1):
            p0 = float(constituents_close.loc[sig_dt, ticker])
            p1 = float(constituents_close.loc[dt_1, ticker]) if (dt_1 is not None and pd.notna(constituents_close.loc[dt_1, ticker])) else np.nan
            p2 = float(constituents_close.loc[dt_2, ticker]) if (dt_2 is not None and pd.notna(constituents_close.loc[dt_2, ticker])) else np.nan
            p3 = float(constituents_close.loc[dt_3, ticker]) if (dt_3 is not None and pd.notna(constituents_close.loc[dt_3, ticker])) else np.nan

            ret_0m = (p1 / p0 - 1.0) if (pd.notna(p1) and p0 > 0) else np.nan
            ret_1m_lag = (p2 / p1 - 1.0) if (pd.notna(p2) and pd.notna(p1) and p1 > 0) else np.nan
            ret_2m_lag = (p3 / p2 - 1.0) if (pd.notna(p3) and pd.notna(p2) and p2 > 0) else np.nan
            ret_3m_hold = (p3 / p0 - 1.0) if (pd.notna(p3) and p0 > 0) else np.nan
            # Buy 1 unit at p0 (0M) + 1 unit at p2 (2M), sell both at p3 (3M)
            if pd.notna(p3) and pd.notna(p2) and p0 > 0 and p2 > 0:
                ret_avg_0m_2m = 0.5 * (p3 / p0 - 1.0) + 0.5 * (p3 / p2 - 1.0)
            else:
                ret_avg_0m_2m = np.nan

            rows.append(
                {
                    "index_key": index_key,
                    "index_name": index_name,
                    "year": sig_dt.year,
                    "signal_month": sig_dt.strftime("%Y-%m"),
                    "signal_date": sig_dt.strftime("%Y-%m-%d"),
                    "rank": rank,
                    "ticker": ticker,
                    "signal_price": round(p0, 2),
                    "signal_month_ret": float(sig_ret),
                    "index_signal_ret": sig_idx_ret,
                    "buy_0m_date": sig_dt.strftime("%Y-%m-%d"),
                    "exit_0m_date": dt_1.strftime("%Y-%m-%d") if dt_1 is not None else "",
                    "ret_0m": ret_0m,
                    "alpha_0m": (ret_0m - idx_0m) if (pd.notna(ret_0m) and pd.notna(idx_0m)) else np.nan,
                    "buy_1m_lag_date": dt_1.strftime("%Y-%m-%d") if dt_1 is not None else "",
                    "exit_1m_lag_date": dt_2.strftime("%Y-%m-%d") if dt_2 is not None else "",
                    "ret_1m_lag": ret_1m_lag,
                    "alpha_1m_lag": (ret_1m_lag - idx_1m) if (pd.notna(ret_1m_lag) and pd.notna(idx_1m)) else np.nan,
                    "buy_2m_lag_date": dt_2.strftime("%Y-%m-%d") if dt_2 is not None else "",
                    "exit_2m_lag_date": dt_3.strftime("%Y-%m-%d") if dt_3 is not None else "",
                    "ret_2m_lag": ret_2m_lag,
                    "alpha_2m_lag": (ret_2m_lag - idx_2m) if (pd.notna(ret_2m_lag) and pd.notna(idx_2m)) else np.nan,
                    "ret_3m_hold": ret_3m_hold,
                    "alpha_3m_hold": (ret_3m_hold - idx_3m_hold) if (pd.notna(ret_3m_hold) and pd.notna(idx_3m_hold)) else np.nan,
                    "ret_avg_0m_2m": ret_avg_0m_2m,
                }
            )

    return pd.DataFrame(rows)


def generate_all_repositories(
    index_keys: Tuple[str, ...] = ("NIFTY_50", "SP_500", "NASDAQ_100"),
    period: str = "15y",
    top_n: int = 10,
    use_cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Generate and persist 15-year worst-performers CSV repositories for all target indices."""
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    repos: Dict[str, pd.DataFrame] = {}
    all_frames: List[pd.DataFrame] = []

    for key in index_keys:
        idx, const, _ = fetch_index_and_constituents(key, period=period, use_cache=use_cache)
        df = build_monthly_worst_repository(key, idx, const, top_n=top_n)
        out_path = REPO_DIR / f"{key.lower()}_{period}_worst_performers.csv"
        df.to_csv(out_path, index=False)
        repos[key] = df
        all_frames.append(df)

    master = pd.concat(all_frames, ignore_index=True)
    master.to_csv(REPO_DIR / f"all_indices_{period}_worst_performers.csv", index=False)
    return repos


if __name__ == "__main__":
    generated = generate_all_repositories()
    for k, frame in generated.items():
        print(
            f"Saved {k}: {len(frame)} rows "
            f"({frame['signal_month'].min()} to {frame['signal_month'].max()}, "
            f"{frame['signal_month'].nunique()} months)"
        )
