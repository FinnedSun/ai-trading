from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from xauusd_lab.data import (
    align_higher_timeframe,
    fetch_yfinance_fallback,
    load_mt5_csv,
)


def test_load_mt5_csv_parses_tab_or_comma_and_converts_to_utc(tmp_path: Path):
    csv_path = tmp_path / "XAUUSD_M15.csv"
    csv_path.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2026.10.01\t10:00:00\t2650.0\t2652.0\t2649.0\t2651.0\t120\t0\t35\n"
        "2026.10.01\t10:15:00\t2651.0\t2653.0\t2650.5\t2652.5\t140\t0\t35\n",
        encoding="utf-8",
    )
    df = load_mt5_csv(csv_path, server_utc_offset_hours=2)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.tz is not None
    assert df.index[0] == pd.Timestamp("2026-10-01 08:00:00", tz="UTC")
    assert df.iloc[0]["volume"] == 120.0


def test_load_mt5_csv_comma_separated_sorts_and_deduplicates(tmp_path: Path):
    csv_path = tmp_path / "XAUUSD_comma.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-10-01 10:15:00,2651.0,2653.0,2650.5,2652.5,140\n"
        "2026-10-01 10:00:00,2650.0,2652.0,2649.0,2651.0,120\n"
        "2026-10-01 10:15:00,2651.5,2653.5,2650.5,2653.0,150\n",
        encoding="utf-8",
    )
    df = load_mt5_csv(csv_path, server_utc_offset_hours=2)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert df.index.is_monotonic_increasing
    assert df.index[0] == pd.Timestamp("2026-10-01 08:00:00", tz="UTC")
    assert df.index[1] == pd.Timestamp("2026-10-01 08:15:00", tz="UTC")
    assert df.iloc[1]["close"] == 2653.0


def test_load_mt5_csv_preserves_explicit_utc_timestamps(tmp_path: Path):
    csv_path = tmp_path / "XAUUSD_utc.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-10-01T08:00:00Z,2650.0,2652.0,2649.0,2651.0,120\n",
        encoding="utf-8",
    )
    df = load_mt5_csv(csv_path, server_utc_offset_hours=2)
    assert df.index[0] == pd.Timestamp("2026-10-01 08:00:00", tz="UTC")


def test_fetch_yfinance_fallback_normalizes_multiindex_and_utc():
    idx = pd.date_range("2026-10-01 08:00", periods=2, freq="15min", tz="America/New_York")
    cols = pd.MultiIndex.from_tuples(
        [
            ("Open", "GC=F"),
            ("High", "GC=F"),
            ("Low", "GC=F"),
            ("Close", "GC=F"),
            ("Adj Close", "GC=F"),
            ("Volume", "GC=F"),
        ]
    )
    mock_df = pd.DataFrame(
        [
            [2650.0, 2652.0, 2649.0, 2651.0, 2651.0, 100.0],
            [2651.0, 2653.0, 2650.0, 2652.0, 2652.0, 120.0],
        ],
        index=idx,
        columns=cols,
    )

    with patch("xauusd_lab.data.yf.download", return_value=mock_df) as mock_download:
        df = fetch_yfinance_fallback(symbol="GC=F", period="5d", interval="15m")

    mock_download.assert_called_once()
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing
    assert df.iloc[0]["close"] == 2651.0


def test_fetch_yfinance_fallback_raises_on_empty_download():
    with patch("xauusd_lab.data.yf.download", return_value=pd.DataFrame()):
        with pytest.raises(ValueError, match="No data returned"):
            fetch_yfinance_fallback(symbol="GC=F", period="5d", interval="15m")


def test_align_higher_timeframe_is_strictly_causal():
    idx_m15 = pd.date_range("2026-10-01 08:00", periods=8, freq="15min", tz="UTC")
    base = pd.DataFrame({"close": range(8)}, index=idx_m15)
    idx_h1 = pd.date_range("2026-10-01 08:00", periods=2, freq="1h", tz="UTC")
    higher = pd.DataFrame({"close": [100.0, 200.0]}, index=idx_h1)
    aligned = align_higher_timeframe(base, higher, prefix="h1")
    # During 08:00-08:45, 08:00 H1 bar is NOT closed yet -> must be NaN; at 09:00 it sees 08:00's 100.0
    assert aligned.loc["2026-10-01 08:45:00+00:00", "h1_close"] != aligned.loc["2026-10-01 08:45:00+00:00", "h1_close"]  # NaN
    assert aligned.loc["2026-10-01 09:00:00+00:00", "h1_close"] == 100.0
    assert aligned.loc["2026-10-01 09:45:00+00:00", "h1_close"] == 100.0


def test_align_higher_timeframe_prefixes_all_columns_and_preserves_base_index():
    idx_m15 = pd.date_range("2026-10-01 08:00", periods=8, freq="15min", tz="UTC", unit="s")
    base = pd.DataFrame({"open": range(8), "close": range(8)}, index=idx_m15)
    idx_h1 = pd.date_range("2026-10-01 08:00", periods=3, freq="1h", tz="UTC", unit="ns")
    higher = pd.DataFrame(
        {"open": [99.0, 199.0, 299.0], "close": [100.0, 200.0, 300.0]},
        index=idx_h1,
    )
    aligned = align_higher_timeframe(base, higher, prefix="h1")
    assert list(aligned.columns) == ["h1_open", "h1_close"]
    assert aligned.index.equals(base.index)
    assert aligned.loc[pd.Timestamp("2026-10-01 09:30:00", tz="UTC"), "h1_open"] == 99.0
    assert aligned.loc[pd.Timestamp("2026-10-01 09:30:00", tz="UTC"), "h1_close"] == 100.0
