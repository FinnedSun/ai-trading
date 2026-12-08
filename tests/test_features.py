import numpy as np
import pandas as pd

from xauusd_lab.features import _compute_adx, build_features


def _make_ohlcv(
    periods: int = 160,
    freq: str = "15min",
    start: str = "2026-10-01 00:00",
    seed: int = 7,
    base_price: float = 2600.0,
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    rng = np.random.default_rng(seed)
    close = base_price + np.cumsum(rng.normal(0, 1.5, len(idx)))
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "volume": rng.integers(50, 200, len(idx)),
        },
        index=idx,
    )


def test_build_features_is_causal_and_stationary():
    df = _make_ohlcv(periods=120, freq="15min", seed=7)
    feats_a = build_features(df)

    df_perturbed = df.copy()
    df_perturbed.iloc[-1, df_perturbed.columns.get_loc("close")] += 500.0
    df_perturbed.iloc[-1, df_perturbed.columns.get_loc("high")] += 500.0
    feats_b = build_features(df_perturbed)

    assert "atr_14" in feats_a.columns
    assert not feats_a.isna().any().any()
    assert np.isfinite(feats_a.to_numpy()).all()
    pd.testing.assert_frame_equal(feats_a.iloc[:-1], feats_b.iloc[:-1])


def test_build_features_with_higher_timeframes_is_causal():
    df_m15 = _make_ohlcv(periods=400, freq="15min", start="2026-09-20 00:00", seed=11)
    df_h1 = _make_ohlcv(periods=150, freq="1h", start="2026-09-18 00:00", seed=12)
    df_h4 = _make_ohlcv(periods=80, freq="4h", start="2026-09-10 00:00", seed=13)

    feats_a = build_features(df_m15, df_h1=df_h1, df_h4=df_h4)
    assert any(col.startswith("h1_") for col in feats_a.columns)
    assert any(col.startswith("h4_") for col in feats_a.columns)
    assert not feats_a.isna().any().any()
    assert np.isfinite(feats_a.to_numpy()).all()

    # Perturb the last H1 bar; M15 bars strictly before that H1 bar's timestamp + 1h must be identical.
    df_h1_pert = df_h1.copy()
    df_h1_pert.iloc[-1, df_h1_pert.columns.get_loc("close")] += 400.0
    df_h1_pert.iloc[-1, df_h1_pert.columns.get_loc("high")] += 400.0
    feats_b = build_features(df_m15, df_h1=df_h1_pert, df_h4=df_h4)

    cutoff = df_h1.index[-1]
    earlier_mask = feats_a.index < cutoff
    assert earlier_mask.any()
    pd.testing.assert_frame_equal(feats_a.loc[earlier_mask], feats_b.loc[earlier_mask])


def test_build_features_stationary_across_price_levels():
    df_base = _make_ohlcv(periods=160, freq="15min", seed=21)
    df_scaled = df_base.copy()
    for col in ("open", "high", "low", "close"):
        df_scaled[col] = df_scaled[col] * 2.5

    feats_base = build_features(df_base)
    feats_scaled = build_features(df_scaled)

    stationary_cols = [c for c in feats_base.columns if c != "atr_14"]
    pd.testing.assert_frame_equal(
        feats_base[stationary_cols],
        feats_scaled[stationary_cols],
        atol=1e-9,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        feats_scaled["atr_14"].to_numpy(),
        feats_base["atr_14"].to_numpy() * 2.5,
        rtol=1e-9,
    )


def test_build_features_handles_flat_bars_and_zero_volume():
    idx = pd.date_range("2026-10-01 00:00", periods=100, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": 2600.0,
            "high": 2600.0,
            "low": 2600.0,
            "close": 2600.0,
            "volume": 0.0,
        },
        index=idx,
    )
    feats = build_features(df)
    assert len(feats) > 0
    assert not feats.isna().any().any()
    assert np.isfinite(feats.to_numpy()).all()


def test_compute_adx_masks_warmup_nan_atr_bars():
    df = _make_ohlcv(periods=60, freq="15min", seed=31)
    adx, _ = _compute_adx(df, period=14)
    # ATR(14) is NaN for the first 13 bars (indices 0..12), so ADX(14) needs at least 13 + 14 bars.
    assert adx.iloc[:26].isna().all()
    assert adx.iloc[26:].notna().all()
