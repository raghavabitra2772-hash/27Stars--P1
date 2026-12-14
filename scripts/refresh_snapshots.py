"""Refresh all bundled 5-year Parquet snapshots (prices, volumes, NIFTY sectors, and 12:15-15:30 IST macros)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import yfinance as yf

from src.constituents import (
    DATA_DIR,
    INDICES,
    fetch_index_and_constituents_with_volume,
    fetch_nifty_sectors,
)
from src.nwog_macro import _extract_wed_aft_1h

SNAP_DIR = DATA_DIR / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)


def refresh_index_snapshots() -> None:
    for key in ["NIFTY_50", "SP_500", "NASDAQ_100"]:
        print(f"Refreshing {key} (5y Close + Volume)...")
        try:
            idx, const, vol, dropped = fetch_index_and_constituents_with_volume(
                key, period="5y", use_cache=False
            )
            if idx.empty or const.empty:
                print(f"  [WARN] Empty download for {key}, keeping existing snapshot.")
                continue
            idx.to_frame(name=INDICES[key].index_ticker).to_parquet(SNAP_DIR / f"{key}_5y_index.parquet")
            const.to_parquet(SNAP_DIR / f"{key}_5y_close.parquet")
            vol.to_parquet(SNAP_DIR / f"{key}_5y_vol.parquet")
            print(
                f"  Saved {key}: {const.shape[0]} days x {const.shape[1]} stocks "
                f"(last date {idx.index[-1].strftime('%Y-%m-%d')}, dropped={len(dropped)})"
            )
        except Exception as exc:
            print(f"  [WARN] Failed to refresh {key}: {exc}")


def refresh_nifty_sectors_snapshot() -> None:
    print("Refreshing NIFTY sectoral indices (5y)...")
    try:
        sec_df = fetch_nifty_sectors(period="5y", use_cache=False)
        if not sec_df.empty:
            sec_df.to_parquet(SNAP_DIR / "NIFTY_SECTORS_5y.parquet")
            print(f"  Saved NIFTY_SECTORS_5y.parquet: {sec_df.shape} (last {sec_df.index[-1].strftime('%Y-%m-%d')})")
    except Exception as exc:
        print(f"  [WARN] Failed to refresh NIFTY sectors: {exc}")


def refresh_nifty_nwog_macro_snapshots() -> None:
    tks = list(INDICES["NIFTY_50"].constituents)
    print("Refreshing NIFTY 50 daily OHLC (5y)...")
    try:
        raw_d = yf.download(["^NSEI"] + tks, period="5y", interval="1d", auto_adjust=True, progress=False, threads=True)
        if not raw_d.empty and isinstance(raw_d.columns, pd.MultiIndex):
            raw_d[["Open", "High", "Low", "Close"]].to_parquet(SNAP_DIR / "NIFTY_50_5y_ohlc.parquet")
            print(f"  Saved NIFTY_50_5y_ohlc.parquet: {raw_d.shape}")
    except Exception as exc:
        print(f"  [WARN] Failed to refresh NIFTY 50 OHLC: {exc}")

    print("Refreshing NIFTY 50 Wednesday 12:15-15:30 IST 1h bars (720d)...")
    try:
        raw_h = yf.download(tks, period="720d", interval="1h", auto_adjust=True, progress=False, threads=True)
        wlo, whi = _extract_wed_aft_1h(raw_h)
        if not wlo.empty and not whi.empty:
            wlo.index = pd.to_datetime(wlo.index)
            whi.index = pd.to_datetime(whi.index)
            wlo.to_parquet(SNAP_DIR / "NIFTY_50_wed_aft_1h_low.parquet")
            whi.to_parquet(SNAP_DIR / "NIFTY_50_wed_aft_1h_high.parquet")
            print(f"  Saved Wednesday 12:15-15:30 IST snapshots: {wlo.shape}")
    except Exception as exc:
        print(f"  [WARN] Failed to refresh NIFTY 50 1h bars: {exc}")


if __name__ == "__main__":
    refresh_index_snapshots()
    refresh_nifty_sectors_snapshot()
    refresh_nifty_nwog_macro_snapshots()
    print("Daily snapshot refresh complete.")
