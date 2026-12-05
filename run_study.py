"""CLI runner to print the Index-Constituent Behavior & Correlation study."""

from __future__ import annotations

import argparse
import pandas as pd

from src.analyzer import (
    AnalysisConfig,
    build_event_panel,
    scan_current_opportunities,
    summarize_by_groups,
)
from src.constituents import INDICES, fetch_index_and_constituents


def main() -> None:
    parser = argparse.ArgumentParser(description="Index-Constituent Divergence & Correlation Study")
    parser.add_argument("--index", choices=list(INDICES.keys()), default="NIFTY_50")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.02, help="Index move threshold (e.g. 0.02 = 2%)")
    parser.add_argument("--cooldown", type=int, default=None, help="Cooldown days between events (defaults to window)")
    args = parser.parse_args()

    cooldown = args.cooldown if args.cooldown is not None else args.window
    cfg = AnalysisConfig(
        event_window=args.window,
        index_up_threshold=args.threshold,
        index_down_threshold=-args.threshold,
        cooldown_days=cooldown,
    )
    index_close, const_df, dropped = fetch_index_and_constituents(args.index, period=args.period)
    print(f"Loaded {INDICES[args.index].name}: {len(index_close)} trading days, {const_df.shape[1]} constituents (dropped: {len(dropped)})")

    panel = build_event_panel(index_close, const_df, cfg)
    if panel.empty:
        print("No events matched the threshold.")
        return

    print(f"\nTotal event-stock observations: {len(panel)} across {panel['date'].nunique()} index events")

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)

    print("\n=== 1. Behavior Matrix (Index Direction x Stock Behavior) ===")
    beh = summarize_by_groups(panel, ["index_direction", "stock_behavior"])
    beh["mean_ret_%"] = (beh["mean_ret"] * 100).round(2)
    beh["alpha_%"] = (beh["mean_alpha"] * 100).round(2)
    beh["win_%"] = (beh["win_rate"] * 100).round(1)
    print(beh[["index_direction", "stock_behavior", "horizon", "n", "mean_ret_%", "alpha_%", "win_%"]].to_string(index=False))

    print("\n=== 2. Correlation Regime Edge (Index Direction x Correlation Regime) ===")
    corr = summarize_by_groups(panel, ["index_direction", "corr_regime"])
    corr["mean_ret_%"] = (corr["mean_ret"] * 100).round(2)
    corr["alpha_%"] = (corr["mean_alpha"] * 100).round(2)
    corr["win_%"] = (corr["win_rate"] * 100).round(1)
    print(corr[["index_direction", "corr_regime", "horizon", "n", "mean_ret_%", "alpha_%", "win_%"]].to_string(index=False))

    info, scan = scan_current_opportunities(index_close, const_df, panel, cfg)
    print(f"\n=== 3. Latest Bar ({info['date'].strftime('%Y-%m-%d')}): Index {info['index_event_ret']*100:+.2f}% ===")
    top_scan = scan.head(10)[["ticker", "stock_event_ret", "stock_behavior", "rolling_corr", "corr_regime", "signal", "best_horizon"]]
    print(top_scan.to_string(index=False))


if __name__ == "__main__":
    main()
