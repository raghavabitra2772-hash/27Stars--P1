"""Index definitions, constituent lists, and cached Yahoo Finance data fetcher."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class IndexConfig:
    """Configuration for a market index and its constituent tickers."""

    key: str
    name: str
    index_ticker: str
    constituents: Tuple[str, ...]


NIFTY_50_TICKERS: Tuple[str, ...] = (
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "BHARTIARTL.NS",
    "INFY.NS",
    "SBIN.NS",
    "LT.NS",
    "ITC.NS",
    "HINDUNILVR.NS",
    "AXISBANK.NS",
    "KOTAKBANK.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "SUNPHARMA.NS",
    "TITAN.NS",
    "ASIANPAINT.NS",
    "M&M.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "ULTRACEMCO.NS",
    "TATAMOTORS.NS",
    "TATASTEEL.NS",
    "JSWSTEEL.NS",
    "HCLTECH.NS",
    "WIPRO.NS",
    "TECHM.NS",
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "ONGC.NS",
    "COALINDIA.NS",
    "BAJAJFINSV.NS",
    "NESTLEIND.NS",
    "GRASIM.NS",
    "INDUSINDBK.NS",
    "CIPLA.NS",
    "DRREDDY.NS",
    "APOLLOHOSP.NS",
    "EICHERMOT.NS",
    "HEROMOTOCO.NS",
    "HINDALCO.NS",
    "SBILIFE.NS",
    "HDFCLIFE.NS",
    "BRITANNIA.NS",
    "TRENT.NS",
    "BEL.NS",
    "SHRIRAMFIN.NS",
    "BPCL.NS",
    "TATACONSUM.NS",
    "BAJAJ-AUTO.NS",
)

BANK_NIFTY_TICKERS: Tuple[str, ...] = (
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "AXISBANK.NS",
    "KOTAKBANK.NS",
    "INDUSINDBK.NS",
    "BANKBARODA.NS",
    "PNB.NS",
    "FEDERALBNK.NS",
    "IDFCFIRSTB.NS",
    "AUBANK.NS",
    "CANBK.NS",
)

NIFTY_NEXT_50_TICKERS: Tuple[str, ...] = (
    "ABB.NS",
    "ADANIENSOL.NS",
    "ADANIGREEN.NS",
    "ADANIPOWER.NS",
    "AMBUJACEM.NS",
    "ATGL.NS",
    "BAJAJHLDNG.NS",
    "BANKBARODA.NS",
    "BERGEPAINT.NS",
    "BHEL.NS",
    "BOSCHLTD.NS",
    "CANBK.NS",
    "CGPOWER.NS",
    "CHOLAFIN.NS",
    "COLPAL.NS",
    "DABUR.NS",
    "DLF.NS",
    "DMART.NS",
    "GAIL.NS",
    "GODREJCP.NS",
    "HAL.NS",
    "HAVELLS.NS",
    "HDFCAMC.NS",
    "ICICIGI.NS",
    "ICICIPRULI.NS",
    "INDHOTEL.NS",
    "INDIGO.NS",
    "IOC.NS",
    "IRCTC.NS",
    "IRFC.NS",
    "JINDALSTEL.NS",
    "JIOFIN.NS",
    "JSWENERGY.NS",
    "LICI.NS",
    "LODHA.NS",
    "LTIM.NS",
    "MARICO.NS",
    "MOTHERSON.NS",
    "NAUKRI.NS",
    "NHPC.NS",
    "PFC.NS",
    "PIDILITIND.NS",
    "PNB.NS",
    "RECLTD.NS",
    "SHREECEM.NS",
    "SIEMENS.NS",
    "TATAPOWER.NS",
    "TORNTPHARM.NS",
    "TVSMOTOR.NS",
    "UNITDSPR.NS",
    "VBL.NS",
    "VEDL.NS",
    "ZYDUSLIFE.NS",
)

NIFTY_100_TICKERS: Tuple[str, ...] = tuple(
    dict.fromkeys(NIFTY_50_TICKERS + NIFTY_NEXT_50_TICKERS)
)

NIFTY_ALPHA_LOWVOL_30_TICKERS: Tuple[str, ...] = (
    "APOLLOHOSP.NS",
    "ASIANPAINT.NS",
    "BAJAJ-AUTO.NS",
    "BHARTIARTL.NS",
    "BRITANNIA.NS",
    "COALINDIA.NS",
    "CUMMINSIND.NS",
    "EICHERMOT.NS",
    "FEDERALBNK.NS",
    "GRASIM.NS",
    "HINDALCO.NS",
    "ICICIBANK.NS",
    "JSWSTEEL.NS",
    "LUPIN.NS",
    "MARICO.NS",
    "MARUTI.NS",
    "MFSL.NS",
    "NESTLEIND.NS",
    "NTPC.NS",
    "PIDILITIND.NS",
    "RELIANCE.NS",
    "SBIN.NS",
    "SBILIFE.NS",
    "SUNPHARMA.NS",
    "TATACONSUM.NS",
    "TITAN.NS",
    "TORNTPHARM.NS",
    "TVSMOTOR.NS",
    "ULTRACEMCO.NS",
    "ZYDUSLIFE.NS",
)

SP_100_TICKERS: Tuple[str, ...] = (
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AMAT", "AMD", "AMGN", "AMT", "AMZN",
    "ANET", "AVGO", "AXP", "BA", "BAC", "BKNG", "BLK", "BMY", "BNY", "BRK-B",
    "C", "CAT", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS", "CVX",
    "DE", "DELL", "DHR", "DIS", "DUK", "EMR", "FDX", "GD", "GE", "GEV",
    "GILD", "GM", "GOOG", "GOOGL", "GS", "HD", "IBM", "INTC", "INTU", "ISRG",
    "JNJ", "JPM", "KO", "LIN", "LLY", "LMT", "LOW", "LRCX", "MA", "MCD",
    "MDLZ", "MDT", "META", "MMM", "MO", "MRK", "MS", "MSFT", "MU", "NEE",
    "NFLX", "NOW", "NVDA", "ORCL", "PANW", "PEP", "PFE", "PG", "PLTR", "PM",
    "QCOM", "RTX", "SBUX", "SCHW", "SNDK", "SO", "T", "TMO", "TMUS", "TSLA",
    "TXN", "UBER", "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
)


def _load_ticker_json(filename: str) -> Tuple[str, ...]:
    path = DATA_DIR / filename
    if path.exists():
        return tuple(json.loads(path.read_text(encoding="utf-8")))
    return ()


SP_500_TICKERS: Tuple[str, ...] = _load_ticker_json("sp500_tickers.json")
NASDAQ_100_TICKERS: Tuple[str, ...] = _load_ticker_json("nasdaq100_tickers.json")

INDICES: Dict[str, IndexConfig] = {
    "NIFTY_50": IndexConfig(
        key="NIFTY_50",
        name="NIFTY 50",
        index_ticker="^NSEI",
        constituents=NIFTY_50_TICKERS,
    ),
    "SP_100": IndexConfig(
        key="SP_100",
        name="S&P 100",
        index_ticker="^OEX",
        constituents=SP_100_TICKERS,
    ),
    "SP_500": IndexConfig(
        key="SP_500",
        name="S&P 500",
        index_ticker="^GSPC",
        constituents=SP_500_TICKERS,
    ),
    "NASDAQ_100": IndexConfig(
        key="NASDAQ_100",
        name="NASDAQ 100",
        index_ticker="^NDX",
        constituents=NASDAQ_100_TICKERS,
    ),
    "NIFTY_ALPHA_LOWVOL_30": IndexConfig(
        key="NIFTY_ALPHA_LOWVOL_30",
        name="NIFTY Alpha Low-Vol 30",
        index_ticker="ALPL30IETF.NS",
        constituents=NIFTY_ALPHA_LOWVOL_30_TICKERS,
    ),
    "NIFTY_100": IndexConfig(
        key="NIFTY_100",
        name="NIFTY 100",
        index_ticker="^CNX100",
        constituents=NIFTY_100_TICKERS,
    ),
    "BANK_NIFTY": IndexConfig(
        key="BANK_NIFTY",
        name="Bank NIFTY",
        index_ticker="^NSEBANK",
        constituents=BANK_NIFTY_TICKERS,
    ),
}


def _extract_field_prices(raw: pd.DataFrame, tickers: List[str], field: str) -> pd.DataFrame:
    """Extract a specific OHLCV field (e.g. 'Close' or 'Volume') from yfinance output."""
    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        if field in level_0:
            out = raw[field].copy()
        elif field == "Close" and "Adj Close" in level_0:
            out = raw["Adj Close"].copy()
        else:
            return pd.DataFrame()
    else:
        if field in raw.columns:
            out = raw[[field]].copy()
            out.columns = tickers[:1]
        elif field == "Close" and "Adj Close" in raw.columns:
            out = raw[["Adj Close"]].copy()
            out.columns = tickers[:1]
        else:
            return pd.DataFrame()

    if isinstance(out, pd.Series):
        out = out.to_frame(name=tickers[0])

    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.sort_index()


def _extract_close_prices(raw: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Extract adjusted close price DataFrame from yfinance output."""
    out = _extract_field_prices(raw, tickers, "Close")
    if out.empty and not raw.empty:
        raise ValueError("Neither 'Close' nor 'Adj Close' found in downloaded data.")
    return out


def _load_parquet_snapshot(
    index_key: str, period: str
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame, List[str]] | None:
    """Load bundled version-independent Parquet snapshot if present."""
    snap_dir = DATA_DIR / "snapshots"
    p_idx = snap_dir / f"{index_key}_{period}_index.parquet"
    p_cls = snap_dir / f"{index_key}_{period}_close.parquet"
    p_vol = snap_dir / f"{index_key}_{period}_vol.parquet"
    if p_idx.exists() and p_cls.exists() and p_vol.exists():
        idx_df = pd.read_parquet(p_idx)
        idx_s = (idx_df["index"] if "index" in idx_df.columns else idx_df.iloc[:, 0]).astype("float64")
        cls_df = pd.read_parquet(p_cls).astype("float64")
        vol_df = pd.read_parquet(p_vol).astype("float64")
        cfg = INDICES[index_key]
        idx_s.name = cfg.index_ticker
        dropped = [c for c in cfg.constituents if c not in cls_df.columns]
        return idx_s, cls_df, vol_df, dropped
    return None


def fetch_index_and_constituents_with_volume(
    index_key: str,
    period: str = "5y",
    use_cache: bool = True,
    cache_max_age_hours: int = 12,
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame, List[str]]:
    """Fetch daily Close AND Volume for the index and its constituents in memory-safe batches.

    Uses local .pkl cache or bundled Parquet snapshots for instant, rate-limit-free cloud boot,
    and falls back to snapshots if Yahoo Finance rate-limits a live refresh.
    """
    if index_key not in INDICES:
        raise ValueError(f"Unknown index_key '{index_key}'. Choose from {list(INDICES.keys())}")

    cfg = INDICES[index_key]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"{index_key}_{period}_vol.pkl"

    if use_cache and cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        if datetime.now() - mtime < timedelta(hours=cache_max_age_hours):
            cached = pd.read_pickle(cache_path)
            return cached["index"], cached["constituents"], cached["volume"], cached["dropped"]

    # Instant cloud boot from bundled Parquet snapshot when not forcing a live refresh
    if use_cache:
        snap = _load_parquet_snapshot(index_key, period)
        if snap is not None:
            return snap

    all_tickers = [cfg.index_ticker] + list(cfg.constituents)
    chunk_size = 100
    close_frames: List[pd.DataFrame] = []
    vol_frames: List[pd.DataFrame] = []

    try:
        for start in range(0, len(all_tickers), chunk_size):
            batch = all_tickers[start : start + chunk_size]
            raw = yf.download(
                tickers=batch,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if not raw.empty:
                c_part = _extract_field_prices(raw, batch, "Close")
                v_part = _extract_field_prices(raw, batch, "Volume")
                if not c_part.empty:
                    close_frames.append(c_part)
                if not v_part.empty:
                    vol_frames.append(v_part)

        if not close_frames:
            raise RuntimeError(f"Empty download for {cfg.name}")

        closes = pd.concat(close_frames, axis=1)
        closes = closes.loc[:, ~closes.columns.duplicated()]
        if cfg.index_ticker not in closes.columns:
            raise RuntimeError(f"Missing index ticker {cfg.index_ticker}")
    except Exception:
        # Graceful fallback to bundled snapshot if Yahoo Finance rate-limits cloud IPs
        snap = _load_parquet_snapshot(index_key, period) or _load_parquet_snapshot(index_key, "5y")
        if snap is not None:
            return snap
        raise

    index_series = closes[cfg.index_ticker].dropna()
    const_df = closes.drop(columns=[cfg.index_ticker], errors="ignore").reindex(index_series.index)

    min_valid = max(30, int(len(index_series) * 0.5))
    valid_cols = [c for c in const_df.columns if const_df[c].notna().sum() >= min_valid]
    dropped = [c for c in cfg.constituents if c not in valid_cols]
    const_df = const_df[valid_cols].ffill(limit=5)

    if vol_frames:
        vols = pd.concat(vol_frames, axis=1)
        vols = vols.loc[:, ~vols.columns.duplicated()]
        vol_df = vols.drop(columns=[cfg.index_ticker], errors="ignore").reindex(
            index=index_series.index, columns=valid_cols
        )
    else:
        vol_df = pd.DataFrame(index=index_series.index, columns=valid_cols, dtype=float)

    pd.to_pickle(
        {"index": index_series, "constituents": const_df, "volume": vol_df, "dropped": dropped},
        cache_path,
    )
    return index_series, const_df, vol_df, dropped


def fetch_index_and_constituents(
    index_key: str,
    period: str = "5y",
    use_cache: bool = True,
    cache_max_age_hours: int = 12,
) -> Tuple[pd.Series, pd.DataFrame, List[str]]:
    """Fetch daily close prices for the index and its constituents.

    Returns:
        (index_series, constituents_df, dropped_tickers)
    """
    if index_key not in INDICES:
        raise ValueError(f"Unknown index_key '{index_key}'. Choose from {list(INDICES.keys())}")

    cfg = INDICES[index_key]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"{index_key}_{period}.pkl"

    if use_cache and cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        if datetime.now() - mtime < timedelta(hours=cache_max_age_hours):
            cached = pd.read_pickle(cache_path)
            return cached["index"], cached["constituents"], cached["dropped"]

    all_tickers = [cfg.index_ticker] + list(cfg.constituents)
    chunk_size = 100
    frames: List[pd.DataFrame] = []
    for start in range(0, len(all_tickers), chunk_size):
        batch = all_tickers[start : start + chunk_size]
        raw = yf.download(
            tickers=batch,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if not raw.empty:
            frames.append(_extract_close_prices(raw, batch))

    if not frames:
        raise RuntimeError(f"Failed to download data for {cfg.name}")
    closes = pd.concat(frames, axis=1)
    closes = closes.loc[:, ~closes.columns.duplicated()]
    if cfg.index_ticker not in closes.columns:
        raise RuntimeError(f"Failed to download index ticker {cfg.index_ticker}")

    index_series = closes[cfg.index_ticker].dropna()
    const_df = closes.drop(columns=[cfg.index_ticker], errors="ignore")
    const_df = const_df.reindex(index_series.index)

    # Drop tickers that are completely empty or have >50% missing data
    min_valid = max(30, int(len(index_series) * 0.5))
    valid_cols = [c for c in const_df.columns if const_df[c].notna().sum() >= min_valid]
    dropped = [c for c in cfg.constituents if c not in valid_cols]
    const_df = const_df[valid_cols].ffill(limit=5)

    pd.to_pickle(
        {"index": index_series, "constituents": const_df, "dropped": dropped},
        cache_path,
    )
    return index_series, const_df, dropped


NIFTY_SECTOR_TICKERS: Dict[str, str] = {
    "IT": "^CNXIT",
    "BANK": "^NSEBANK",
    "AUTO": "^CNXAUTO",
    "PHARMA": "^CNXPHARMA",
    "FMCG": "^CNXFMCG",
    "METAL": "^CNXMETAL",
    "ENERGY": "^CNXENERGY",
    "INFRA": "^CNXINFRA",
    "NIFTY": "^NSEI",
}

NIFTY_STOCK_TO_SECTOR: Dict[str, str] = {
    "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT", "TECHM.NS": "IT",
    "HDFCBANK.NS": "BANK", "ICICIBANK.NS": "BANK", "SBIN.NS": "BANK", "KOTAKBANK.NS": "BANK",
    "AXISBANK.NS": "BANK", "INDUSINDBK.NS": "BANK", "BAJFINANCE.NS": "BANK", "BAJAJFINSV.NS": "BANK",
    "HDFCLIFE.NS": "BANK", "SBILIFE.NS": "BANK", "SHRIRAMFIN.NS": "BANK", "JIOFIN.NS": "BANK",
    "MARUTI.NS": "AUTO", "M&M.NS": "AUTO", "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO",
    "HEROMOTOCO.NS": "AUTO", "TMPV.NS": "AUTO", "TATAMOTORS.NS": "AUTO",
    "SUNPHARMA.NS": "PHARMA", "CIPLA.NS": "PHARMA", "DRREDDY.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG", "NESTLEIND.NS": "FMCG", "TATACONSUM.NS": "FMCG",
    "TRENT.NS": "FMCG", "TITAN.NS": "FMCG", "ASIANPAINT.NS": "FMCG",
    "TATASTEEL.NS": "METAL", "JSWSTEEL.NS": "METAL", "HINDALCO.NS": "METAL",
    "RELIANCE.NS": "ENERGY", "ONGC.NS": "ENERGY", "NTPC.NS": "ENERGY", "POWERGRID.NS": "ENERGY",
    "COALINDIA.NS": "ENERGY", "BPCL.NS": "ENERGY",
    "LT.NS": "INFRA", "ULTRACEMCO.NS": "INFRA", "GRASIM.NS": "INFRA", "ADANIPORTS.NS": "INFRA",
    "ADANIENT.NS": "INFRA", "BEL.NS": "INFRA", "BHARTIARTL.NS": "INFRA",
}


def fetch_nifty_sectors(
    period: str = "5y",
    use_cache: bool = True,
    cache_max_age_hours: int = 24,
) -> pd.DataFrame:
    """Fetch daily Close prices for NIFTY sectoral indices (used for Stock-vs-Sector SMT)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"NIFTY_SECTORS_{period}.pkl"
    snap_path = DATA_DIR / "snapshots" / "NIFTY_SECTORS_5y.parquet"

    if use_cache and cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        if datetime.now() - mtime < timedelta(hours=cache_max_age_hours):
            obj = pd.read_pickle(cache_path)
            if isinstance(obj, pd.DataFrame) and not obj.empty:
                return obj

    if use_cache and period == "5y" and snap_path.exists():
        return pd.read_parquet(snap_path)

    # Also check if 15y cache exists locally when requesting 5y/10y
    cache_15 = DATA_DIR / "NIFTY_SECTORS_15y.pkl"
    if use_cache and cache_15.exists() and period in ("5y", "10y"):
        df15 = pd.read_pickle(cache_15)
        if isinstance(df15, pd.DataFrame) and not df15.empty:
            yrs = 5 if period == "5y" else 10
            cutoff = df15.index[-1] - pd.DateOffset(years=yrs)
            return df15[df15.index >= cutoff].copy()

    try:
        raw = yf.download(
            tickers=list(NIFTY_SECTOR_TICKERS.values()),
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        closes = _extract_field_prices(raw, list(NIFTY_SECTOR_TICKERS.values()), "Close")
        rev_map = {v: k for k, v in NIFTY_SECTOR_TICKERS.items()}
        sec_df = closes.rename(columns=rev_map).ffill(limit=5)
        if not sec_df.empty:
            pd.to_pickle(sec_df, cache_path)
            return sec_df
    except Exception:
        pass

    if snap_path.exists():
        return pd.read_parquet(snap_path)
    return pd.DataFrame()
