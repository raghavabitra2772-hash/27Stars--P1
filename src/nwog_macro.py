"""NWOG (New Week Opening Gap) + US CPI/FOMC Wednesday Macro (12:15-15:30 IST) engine."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from src.constituents import DATA_DIR, INDICES

# Exact US FOMC + US CPI Wednesday dates (deduplicated per ISO week) for 2024-2026
EXACT_MACRO_WEDS_2024_2026 = {
    "2024-01-10", "2024-01-31", "2024-02-14", "2024-03-13", "2024-03-20",
    "2024-04-10", "2024-05-01", "2024-05-15", "2024-06-12", "2024-07-10",
    "2024-07-31", "2024-08-14", "2024-09-11", "2024-09-18", "2024-10-09",
    "2024-11-06", "2024-11-13", "2024-12-11", "2024-12-18",
    "2025-01-15", "2025-01-29", "2025-02-12", "2025-03-12", "2025-03-19",
    "2025-04-09", "2025-05-07", "2025-05-14", "2025-06-11", "2025-06-18",
    "2025-07-16", "2025-07-30", "2025-08-13", "2025-09-10", "2025-09-17",
    "2025-10-15", "2025-10-29", "2025-11-12", "2025-12-10", "2025-12-17",
    "2026-01-14", "2026-01-28", "2026-02-11", "2026-03-11", "2026-03-18",
    "2026-04-15", "2026-04-29", "2026-05-13", "2026-06-10", "2026-06-17",
    "2026-07-15", "2026-07-29", "2026-08-12", "2026-09-09", "2026-09-16",
    "2026-10-14", "2026-10-28", "2026-11-11", "2026-12-09",
}


def get_macro_iso_weeks(start_year: int = 2011, end_year: int = 2028) -> set[Tuple[int, int]]:
    """Return set of (iso_year, iso_week) for US CPI & FOMC announcement weeks."""
    weeks: set[Tuple[int, int]] = set()
    for ds in EXACT_MACRO_WEDS_2024_2026:
        iso = pd.Timestamp(ds).isocalendar()
        weeks.add((int(iso.year), int(iso.week)))
    for yr in range(start_year, end_year + 1):
        if 2024 <= yr <= 2026:
            continue
        for mo in range(1, 13):
            iso_cpi = pd.Timestamp(year=yr, month=mo, day=13).isocalendar()
            weeks.add((int(iso_cpi.year), int(iso_cpi.week)))
        for mo, day in [(1, 28), (3, 19), (5, 2), (6, 17), (7, 29), (9, 18), (11, 4), (12, 16)]:
            iso_fomc = pd.Timestamp(year=yr, month=mo, day=day).isocalendar()
            weeks.add((int(iso_fomc.year), int(iso_fomc.week)))
    return weeks


def _extract_wed_aft_1h(raw_h: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Wednesday 12:15-15:30 IST High and Low per date and ticker from 1h Yahoo data."""
    if raw_h is None or raw_h.empty:
        return pd.DataFrame(), pd.DataFrame()
    idx_ist = raw_h.index.tz_convert("Asia/Kolkata") if raw_h.index.tz is not None else raw_h.index
    h_high = raw_h["High"].copy() if isinstance(raw_h.columns, pd.MultiIndex) else pd.DataFrame()
    h_low = raw_h["Low"].copy() if isinstance(raw_h.columns, pd.MultiIndex) else pd.DataFrame()
    if h_high.empty or h_low.empty:
        return pd.DataFrame(), pd.DataFrame()
    h_high.index = idx_ist
    h_low.index = idx_ist
    aft_mask = (idx_ist.day_of_week == 2) & (idx_ist.hour >= 12)
    wed_hi = h_high[aft_mask].groupby(h_high[aft_mask].index.date).max()
    wed_lo = h_low[aft_mask].groupby(h_low[aft_mask].index.date).min()
    return wed_lo, wed_hi


def _load_nifty_ohlc_and_wed_1h(
    period: str = "5y",
    use_cache: bool = True,
    cache_max_age_hours: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load NIFTY 50 daily OHLC + Wednesday 12:15-15:30 IST High/Low with cloud-safe Parquet fallback."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    snap_dir = DATA_DIR / "snapshots"
    daily_15_pkl = DATA_DIR / "NIFTY_50_15y_ohlcv.pkl"
    hourly_2y_pkl = DATA_DIR / "NIFTY_50_2y_1h.pkl"
    snap_ohlc = snap_dir / "NIFTY_50_5y_ohlc.parquet"
    snap_wed_lo = snap_dir / "NIFTY_50_wed_aft_1h_low.parquet"
    snap_wed_hi = snap_dir / "NIFTY_50_wed_aft_1h_high.parquet"

    d_open = d_high = d_low = d_close = pd.DataFrame()
    wed_lo = wed_hi = pd.DataFrame()

    # 1) Daily OHLC: prefer local 15Y pkl cache if available, else bundled 5Y parquet, else live download
    if use_cache and daily_15_pkl.exists():
        raw_d = pd.read_pickle(daily_15_pkl)
        if isinstance(raw_d.columns, pd.MultiIndex) and "Open" in raw_d.columns.get_level_values(0):
            d_open, d_high, d_low, d_close = raw_d["Open"], raw_d["High"], raw_d["Low"], raw_d["Close"]
    elif use_cache and snap_ohlc.exists():
        raw_s = pd.read_parquet(snap_ohlc)
        if isinstance(raw_s.columns, pd.MultiIndex):
            d_open, d_high, d_low, d_close = raw_s["Open"], raw_s["High"], raw_s["Low"], raw_s["Close"]

    if d_close.empty:
        try:
            tks = list(INDICES["NIFTY_50"].constituents)
            raw_d = yf.download(["^NSEI"] + tks, period=period, interval="1d", auto_adjust=True, progress=False, threads=True)
            if not raw_d.empty and isinstance(raw_d.columns, pd.MultiIndex):
                d_open, d_high, d_low, d_close = raw_d["Open"], raw_d["High"], raw_d["Low"], raw_d["Close"]
                if period == "15y":
                    pd.to_pickle(raw_d, daily_15_pkl)
        except Exception:
            if snap_ohlc.exists():
                raw_s = pd.read_parquet(snap_ohlc)
                if isinstance(raw_s.columns, pd.MultiIndex):
                    d_open, d_high, d_low, d_close = raw_s["Open"], raw_s["High"], raw_s["Low"], raw_s["Close"]

    # 2) Wednesday 12:15-15:30 IST High/Low: prefer local 2Y 1h pkl, else bundled parquet, else live download
    if use_cache and hourly_2y_pkl.exists():
        raw_h = pd.read_pickle(hourly_2y_pkl)
        wed_lo, wed_hi = _extract_wed_aft_1h(raw_h)
    elif use_cache and snap_wed_lo.exists() and snap_wed_hi.exists():
        wed_lo = pd.read_parquet(snap_wed_lo)
        wed_hi = pd.read_parquet(snap_wed_hi)
        wed_lo.index = pd.to_datetime(wed_lo.index).date
        wed_hi.index = pd.to_datetime(wed_hi.index).date

    if wed_lo.empty and not use_cache:
        try:
            tks = list(INDICES["NIFTY_50"].constituents)
            raw_h = yf.download(tks, period="720d", interval="1h", auto_adjust=True, progress=False, threads=True)
            if not raw_h.empty:
                pd.to_pickle(raw_h, hourly_2y_pkl)
                wed_lo, wed_hi = _extract_wed_aft_1h(raw_h)
        except Exception:
            if snap_wed_lo.exists() and snap_wed_hi.exists():
                wed_lo = pd.read_parquet(snap_wed_lo)
                wed_hi = pd.read_parquet(snap_wed_hi)
                wed_lo.index = pd.to_datetime(wed_lo.index).date
                wed_hi.index = pd.to_datetime(wed_hi.index).date

    return d_open, d_high, d_low, d_close, wed_lo, wed_hi


def fetch_nifty_nwog_macro_zones(
    period: str = "5y",
    use_cache: bool = True,
    min_gap: float = 0.0075,
    min_wk_trend: float = 0.015,
) -> Dict[str, Tuple[List[tuple], List[tuple]]]:
    """Build causal NWOG and US CPI/FOMC Wednesday Macro zones for NIFTY 50 constituents.

    Uses exact 12:15-15:30 IST 1h High-Low whenever available (2024-2026+) and falls back to
    Wednesday daily High-Low for earlier historical years.
    Returns:
        {ticker: (nwogs, macros)}, where each entry is (formed_timestamp, kind, lo, hi).
    """
    d_open, d_high, d_low, d_close, wed_lo, wed_hi = _load_nifty_ohlc_and_wed_1h(period=period, use_cache=use_cache)
    if d_close.empty:
        return {}

    dts = d_close.index.sort_values()
    d_open = d_open.reindex(dts)
    d_high = d_high.reindex(dts)
    d_low = d_low.reindex(dts)
    d_close = d_close.reindex(dts).ffill(limit=5)

    iso_cal = dts.isocalendar()
    week_ids = list(zip(iso_cal.year.values, iso_cal.week.values))
    wk_df = pd.DataFrame({"dt": dts, "wk": week_ids, "wd": dts.day_of_week})
    wk_groups = [
        (wk, grp["dt"].iloc[0], grp["dt"].iloc[-1], grp[grp["wd"] == 2]["dt"])
        for wk, grp in wk_df.groupby("wk", sort=False)
    ]
    dt_to_pos = {d: idx for idx, d in enumerate(dts)}
    macro_weeks = get_macro_iso_weeks(int(dts[0].year), int(dts[-1].year) + 1)

    zones_map: Dict[str, Tuple[List[tuple], List[tuple]]] = {}
    tks = [c for c in d_close.columns if c != "^NSEI"]
    for tk in tks:
        o = d_open[tk].values
        h = d_high[tk].values
        l = d_low[tk].values
        c = d_close[tk].values

        nwogs: List[tuple] = []
        for k in range(1, len(dts)):
            if week_ids[k] != week_ids[k - 1]:
                pc, co = c[k - 1], o[k]
                if np.isfinite(pc) and np.isfinite(co) and pc > 0:
                    gap = (co - pc) / pc
                    if gap <= -min_gap:
                        nwogs.append((pd.Timestamp(dts[k]), "BEAR_NWOG", float(co), float(pc)))
                    elif gap >= min_gap:
                        nwogs.append((pd.Timestamp(dts[k]), "BULL_NWOG", float(pc), float(co)))

        macros: List[tuple] = []
        for wk, f_dt, l_dt, weds in wk_groups:
            if wk not in macro_weeks or weds.empty:
                continue
            fp, lp = dt_to_pos[f_dt], dt_to_pos[l_dt]
            wo, wc = o[fp], c[lp]
            if not (np.isfinite(wo) and np.isfinite(wc) and wo > 0):
                continue
            wk_ret = (wc - wo) / wo
            if abs(wk_ret) < min_wk_trend:
                continue
            pol = "BULL_MACRO" if wk_ret > 0 else "BEAR_MACRO"
            w_dt = pd.Timestamp(weds.iloc[0])
            wdk = w_dt.date()
            if (not wed_lo.empty) and (wdk in wed_lo.index) and (tk in wed_lo.columns):
                mlo = float(wed_lo.loc[wdk, tk])
                mhi = float(wed_hi.loc[wdk, tk])
            else:
                wp = dt_to_pos[w_dt]
                mlo, mhi = float(l[wp]), float(h[wp])
            if np.isfinite(mlo) and np.isfinite(mhi) and mhi >= mlo > 0:
                macros.append((pd.Timestamp(l_dt), pol, mlo, mhi))

        zones_map[tk] = (nwogs, macros)

    return zones_map


def evaluate_nwog_macro_at_date(
    ticker: str,
    dt: pd.Timestamp,
    price: float,
    zones_map: Optional[Dict[str, Tuple[List[tuple], List[tuple]]]],
    tol: float = 0.025,
) -> Tuple[str, str, bool, float, str]:
    """Evaluate Pure Bull NWOG + Macro Combo (Bearish NWOG + Bullish Macro, zero Bear Conflict).

    Returns:
        (code, label, is_pure_bull, boost_mult, zone_text)
    """
    if not zones_map or ticker not in zones_map or not np.isfinite(price) or price <= 0:
        return "UNAVAILABLE", "N/A (NIFTY 50 Only)", False, 1.0, "—"

    nwogs, macros = zones_map[ticker]
    dt_ts = pd.Timestamp(dt)

    bear_n = [(d, lo, hi) for (d, k, lo, hi) in nwogs if d <= dt_ts and k == "BEAR_NWOG"]
    bull_n = [(d, lo, hi) for (d, k, lo, hi) in nwogs if d <= dt_ts and k == "BULL_NWOG"]
    bull_m = [(d, lo, hi) for (d, k, lo, hi) in macros if d <= dt_ts and k == "BULL_MACRO"]
    bear_m = [(d, lo, hi) for (d, k, lo, hi) in macros if d <= dt_ts and k == "BEAR_MACRO"]

    def near(p: float, lo: float, hi: float) -> bool:
        return (lo * (1.0 - tol)) <= p <= (hi * (1.0 + tol))

    def close(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
        return max(lo1, lo2) <= min(hi1, hi2) * (1.0 + tol)

    bull_pairs = []
    for _, nlo, nhi in bear_n:
        if not near(price, nlo, nhi):
            continue
        for _, mlo, mhi in bull_m:
            if close(nlo, nhi, mlo, mhi) and near(price, mlo, mhi):
                bull_pairs.append((nlo, nhi, mlo, mhi))

    bear_cnt = 0
    for _, nlo, nhi in bull_n:
        if not near(price, nlo, nhi):
            continue
        for _, mlo, mhi in bear_m:
            if close(nlo, nhi, mlo, mhi) and near(price, mlo, mhi):
                bear_cnt += 1

    if len(bull_pairs) > 0 and bear_cnt == 0:
        nlo, nhi, mlo, mhi = bull_pairs[-1]
        z_txt = f"NWOG {nlo:,.0f}–{nhi:,.0f} · Macro {mlo:,.0f}–{mhi:,.0f}"
        return "PURE_BULL", "Pure Bull Combo (1.50×)", True, 1.50, z_txt
    if len(bull_pairs) > 0 and bear_cnt > 0:
        return "MIXED", "Mixed (Bull + Bear)", False, 1.00, "—"
    if bear_cnt > 0:
        return "BEAR_ONLY", "Bear Combo Nearby", False, 1.00, "—"
    return "NO_COMBO", "Clean / No Combo", False, 1.00, "—"
