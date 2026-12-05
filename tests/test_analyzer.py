"""Unit tests for the Index-Constituent Divergence & Correlation analyzer."""

import numpy as np
import pandas as pd

from src.analyzer import (
    HORIZONS,
    AnalysisConfig,
    build_event_panel,
    classify_corr_regime,
    classify_stock_behavior,
    compute_indicator_series,
    run_monthly_contrarian_strategy,
    scan_current_opportunities,
    summarize_by_groups,
)


def _make_synthetic_market(n_days: int = 300) -> tuple[pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=n_days)

    # Index returns with a few sharp +/-3% moves over 5 days
    idx_daily = rng.normal(0.0004, 0.008, size=n_days)
    idx_daily[40:45] = 0.008   # ~+4% 5-day rally
    idx_daily[100:105] = -0.009  # ~-4.5% 5-day selloff
    index_close = pd.Series(1000.0 * np.cumprod(1.0 + idx_daily), index=dates, name="^NSEI")

    # Stock A: High positive correlation
    stk_a = 100.0 * np.cumprod(1.0 + 1.1 * idx_daily + rng.normal(0, 0.002, n_days))
    # Stock B: Inverse correlation
    stk_b = 100.0 * np.cumprod(1.0 - 0.8 * idx_daily + rng.normal(0, 0.003, n_days))
    # Stock C: Flat/consolidating
    stk_c = 100.0 * np.cumprod(1.0 + rng.normal(0, 0.0005, n_days))

    const_df = pd.DataFrame(
        {"POS.NS": stk_a, "INV.NS": stk_b, "FLAT.NS": stk_c},
        index=dates,
    )
    return index_close, const_df


def test_classifications():
    assert classify_stock_behavior(0.02, 0.005) == "Moved Up"
    assert classify_stock_behavior(-0.01, 0.005) == "Fell Down"
    assert classify_stock_behavior(0.002, 0.005) == "Consolidated"

    assert classify_corr_regime(-0.25, -0.1, 0.6) == "Inverse Corr"
    assert classify_corr_regime(0.30, -0.1, 0.6) == "Low / Moderate Corr"
    assert classify_corr_regime(0.75, -0.1, 0.6) == "High Positive Corr"


def test_event_panel_and_summaries():
    index_close, const_df = _make_synthetic_market()
    cfg = AnalysisConfig(
        event_window=5,
        index_up_threshold=0.02,
        index_down_threshold=-0.02,
        stock_consolidation_band=0.005,
        corr_window=20,
        cooldown_days=5,
    )
    panel = build_event_panel(index_close, const_df, cfg)
    assert not panel.empty
    for h in HORIZONS:
        assert f"fwd_{h}" in panel.columns
        assert f"alpha_{h}" in panel.columns

    beh_summary = summarize_by_groups(panel, ["index_direction", "stock_behavior"])
    assert not beh_summary.empty
    assert set(beh_summary["horizon"].unique()).issubset(set(HORIZONS.keys()))

    corr_summary = summarize_by_groups(panel, ["index_direction", "corr_regime"])
    assert not corr_summary.empty


def test_indicator_and_scanner():
    index_close, const_df = _make_synthetic_market()
    cfg = AnalysisConfig()
    ind = compute_indicator_series(index_close, const_df, cfg)
    assert len(ind) == len(index_close)
    assert {"pct_moved_up", "pct_consolidated", "pct_fell_down", "avg_rolling_corr"}.issubset(
        ind.columns
    )

    panel = build_event_panel(index_close, const_df, cfg)
    info, scan = scan_current_opportunities(index_close, const_df, panel, cfg)
    assert "index_event_ret" in info
    assert len(scan) == 3
    assert "signal" in scan.columns


def test_monthly_contrarian_strategy():
    index_close, const_df = _make_synthetic_market(n_days=400)
    res = run_monthly_contrarian_strategy(
        index_close,
        const_df,
        min_index_up=0.0,
        max_stock_ret=0.0,
        top_n_worst=None,
        idle_mode="cash",
    )
    assert not res["monthly_df"].empty
    assert "strategy_equity" in res["monthly_df"].columns
    assert "cagr" in res["strategy_metrics"]
