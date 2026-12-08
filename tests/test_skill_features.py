"""Tests for causal skill_features module."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xauusd_lab.skill_features import build_skill_features


def _make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    close = 2700.0 + np.cumsum(rng.normal(0, 3.0, size=n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + rng.uniform(0.5, 4.0, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.5, 4.0, size=n)
    vol = rng.integers(50, 500, size=n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_skill_features_no_lookahead() -> None:
    df = _make_ohlcv(300, seed=7)
    cutoff = 200
    feats_full = build_skill_features(df)

    df_mut = df.copy()
    df_mut.iloc[cutoff + 1 :, df_mut.columns.get_loc("close")] *= 1.25
    df_mut.iloc[cutoff + 1 :, df_mut.columns.get_loc("high")] *= 1.30
    df_mut.iloc[cutoff + 1 :, df_mut.columns.get_loc("low")] *= 0.80
    feats_mut = build_skill_features(df_mut)

    pd.testing.assert_frame_equal(
        feats_full.iloc[: cutoff + 1],
        feats_mut.iloc[: cutoff + 1],
    )


def test_skill_features_finite_and_columns() -> None:
    df = _make_ohlcv(300, seed=11)
    feats = build_skill_features(df)
    assert len(feats) == len(df)
    expected_cols = {
        "smc_structure_dir",
        "smc_bos_bull",
        "smc_choch_bull",
        "smc_ob_bull_dist",
        "smc_signal",
        "candle_composite_score",
        "tech_ema_12_26_diff",
        "tech_obv_z_20",
        "vol_hv_pct_120",
        "vol_parkinson_20",
    }
    assert expected_cols.issubset(set(feats.columns))
    tail = feats.iloc[150:]
    assert np.isfinite(tail.to_numpy()).all()
