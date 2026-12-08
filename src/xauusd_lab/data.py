"""MT5 CSV and yfinance OHLCV loaders plus causal multi-timeframe alignment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from xauusd_lab.config import FinexBrokerProfile

OHLCV_COLUMNS: list[str] = ["open", "high", "low", "close", "volume"]
_DEFAULT_SERVER_UTC_OFFSET_HOURS: int = FinexBrokerProfile().server_utc_offset_hours
_TIMESTAMP_COLUMN_CANDIDATES: tuple[str, ...] = (
    "timestamp",
    "datetime",
    "time",
    "date",
    "gmt time",
    "local time",
    "unnamed: 0",
)


def _to_utc_index(index: pd.Index) -> pd.DatetimeIndex:
    """Normalize a DatetimeIndex (or datetime-like index) to UTC."""
    dt_index = pd.DatetimeIndex(pd.to_datetime(index))
    if dt_index.tz is None:
        return dt_index.tz_localize("UTC")
    return dt_index.tz_convert("UTC")


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize OHLCV columns, numeric types, UTC index, sorting, and deduplication."""
    missing = [col for col in ("open", "high", "low", "close") if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    out = df.copy()
    if "volume" not in out.columns:
        out["volume"] = 0.0

    out = out[OHLCV_COLUMNS].astype(float)
    out.index = _to_utc_index(out.index)
    out.index.name = "timestamp"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def _detect_csv_separator(path: Path) -> str:
    """Infer delimiter from the first non-empty line of a CSV/TSV file."""
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if "\t" in stripped:
                return "\t"
            if ";" in stripped:
                return ";"
            return ","
    raise ValueError(f"CSV file is empty: {path}")


def _extract_utc_timestamps(df: pd.DataFrame, server_utc_offset_hours: int) -> pd.Series:
    """Parse date/time column(s) into a UTC timezone-aware datetime Series."""
    if "date" in df.columns and "time" in df.columns:
        raw_ts = df["date"].astype(str).str.strip() + " " + df["time"].astype(str).str.strip()
    else:
        ts_col = next((col for col in _TIMESTAMP_COLUMN_CANDIDATES if col in df.columns), None)
        if ts_col is None:
            raise ValueError(
                f"Could not locate timestamp column(s) in CSV columns: {list(df.columns)}"
            )
        raw_ts = df[ts_col].astype(str).str.strip()

    parsed = pd.to_datetime(raw_ts)
    if parsed.dt.tz is not None:
        return parsed.dt.tz_convert("UTC")
    return (parsed - pd.Timedelta(hours=server_utc_offset_hours)).dt.tz_localize("UTC")


def _select_volume_series(df: pd.DataFrame) -> pd.Series:
    """Resolve the volume series from standard or MT5 CSV columns."""
    if "volume" in df.columns:
        return pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    has_vol = "vol" in df.columns
    has_tickvol = "tickvol" in df.columns
    if has_vol and has_tickvol:
        vol_series = pd.to_numeric(df["vol"], errors="coerce").fillna(0.0)
        if (vol_series > 0).any():
            return vol_series
        return pd.to_numeric(df["tickvol"], errors="coerce").fillna(0.0)
    if has_tickvol:
        return pd.to_numeric(df["tickvol"], errors="coerce").fillna(0.0)
    if has_vol:
        return pd.to_numeric(df["vol"], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index, dtype=float)


def load_mt5_csv(
    path: Path,
    server_utc_offset_hours: int = _DEFAULT_SERVER_UTC_OFFSET_HOURS,
) -> pd.DataFrame:
    """Load an MT5 tab-separated or standard comma-separated OHLCV CSV into UTC.

    Naive timestamps are treated as broker server time (``UTC + server_utc_offset_hours``)
    and converted to UTC. Timezone-aware timestamps are converted directly to UTC.
    """
    csv_path = Path(path)
    sep = _detect_csv_separator(csv_path)
    raw = pd.read_csv(csv_path, sep=sep, encoding="utf-8-sig")
    raw.columns = [str(col).strip().strip("<>").lower() for col in raw.columns]

    timestamps = _extract_utc_timestamps(raw, server_utc_offset_hours=server_utc_offset_hours)
    raw["volume"] = _select_volume_series(raw)
    raw = raw.set_index(pd.DatetimeIndex(timestamps, name="timestamp"))
    return _normalize_ohlcv(raw)


def fetch_yfinance_fallback(
    symbol: str = "GC=F",
    period: str = "60d",
    interval: str = "15m",
) -> pd.DataFrame:
    """Download OHLCV data via yfinance and normalize it to the lab schema."""
    raw = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )
    if raw is None or raw.empty:
        raise ValueError(
            f"No data returned from yfinance for symbol={symbol!r}, "
            f"period={period!r}, interval={interval!r}"
        )

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(col).strip().lower() for col in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    return _normalize_ohlcv(df)


def align_higher_timeframe(
    base_df: pd.DataFrame,
    higher_df: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    """Align higher-timeframe bars onto ``base_df.index`` strictly causally.

    Shifts ``higher_df`` forward by 1 bar (``shift(1)``) so a bar opened at ``t`` is
    not visible until the next higher-timeframe bar timestamp, then backward-fills onto
    ``base_df.index`` via ``pd.merge_asof(..., direction="backward")``.
    """
    prefixed_cols = [f"{prefix}_{col}" for col in higher_df.columns]
    if base_df.empty:
        return pd.DataFrame(index=base_df.index, columns=prefixed_cols, dtype=float)

    if higher_df.empty:
        return pd.DataFrame(index=base_df.index, columns=prefixed_cols, dtype=float)

    higher_sorted = higher_df.copy()
    higher_sorted.index = _to_utc_index(higher_sorted.index).as_unit("ns")
    higher_sorted = higher_sorted.sort_index()
    higher_sorted = higher_sorted[~higher_sorted.index.duplicated(keep="last")]

    # Shift by 1 bar so only closed higher-timeframe bars are observable at or after close.
    higher_shifted = higher_sorted.shift(1)
    higher_shifted.columns = prefixed_cols
    right = higher_shifted.reset_index(names="_ts")

    base_ts = _to_utc_index(base_df.index).as_unit("ns")
    left = pd.DataFrame({"_ts": base_ts, "_orig_pos": range(len(base_df))}).sort_values(
        "_ts", kind="mergesort"
    )

    merged = pd.merge_asof(left, right, on="_ts", direction="backward")
    merged = merged.sort_values("_orig_pos", kind="mergesort")
    result = merged[prefixed_cols].copy()
    result.index = base_df.index
    return result
