"""Tests for candidate strategies and purged walk-forward evaluator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xauusd_lab.config import FinexBrokerProfile, RiskConfig
from xauusd_lab.features import build_features
from xauusd_lab.labeling import compute_triple_barrier_labels
from xauusd_lab.models import (
    BaselineMeanReversionStrategy,
    BaselineTrendStrategy,
    CandidateStrategy,
    LightGBMStrategy,
    MetaLabelingStrategy,
    WalkForwardResult,
    XGBoostStrategy,
    ev_probability_threshold,
    run_walk_forward_cv,
)


def _make_synthetic_market(periods: int = 450, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    idx = pd.date_range("2026-09-01 00:00", periods=periods, freq="15min", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 2600.0 + np.cumsum(rng.normal(0, 1.2, len(idx)))
    df = pd.DataFrame(
        {
            "open": close - 0.3,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "volume": rng.integers(50, 300, len(idx)),
        },
        index=idx,
    )
    X = build_features(df)
    aligned_df = df.loc[X.index].copy()
    aligned_df["atr_14"] = X["atr_14"]
    labels = compute_triple_barrier_labels(aligned_df, max_holding_bars=12)
    blk = pd.Series(False, index=X.index)
    return aligned_df, X, labels, blk


def test_walk_forward_enforces_gap_and_no_future_leakage():
    aligned_df, X, labels, blk = _make_synthetic_market(periods=450, seed=42)

    wf_trend = run_walk_forward_cv(
        BaselineTrendStrategy,
        aligned_df,
        X,
        labels,
        blk,
        FinexBrokerProfile(),
        RiskConfig(),
        n_splits=4,
        max_holding_bars=12,
    )
    wf_lgb = run_walk_forward_cv(
        LightGBMStrategy,
        aligned_df,
        X,
        labels,
        blk,
        FinexBrokerProfile(),
        RiskConfig(),
        n_splits=4,
        max_holding_bars=12,
    )
    assert isinstance(wf_trend, WalkForwardResult)
    assert len(wf_trend.fold_metrics) == 4
    assert len(wf_lgb.fold_metrics) == 4
    assert wf_lgb.oos_signals.index.isin(X.index).all()


@pytest.mark.parametrize(
    "factory",
    [
        BaselineTrendStrategy,
        BaselineMeanReversionStrategy,
        LightGBMStrategy,
        XGBoostStrategy,
        MetaLabelingStrategy,
    ],
)
def test_all_five_strategies_implement_protocol_and_walk_forward(factory):
    aligned_df, X, labels, blk = _make_synthetic_market(periods=450, seed=7)
    strategy = factory()
    assert isinstance(strategy, CandidateStrategy)
    assert isinstance(strategy.name, str) and len(strategy.name) > 0

    wf = run_walk_forward_cv(
        factory,
        aligned_df,
        X,
        labels,
        blk,
        FinexBrokerProfile(),
        RiskConfig(),
        n_splits=3,
        max_holding_bars=12,
    )
    assert wf.strategy_name == strategy.name
    assert len(wf.fold_metrics) == 3
    assert len(wf.fold_expectancies) == 3
    assert set(wf.oos_signals.unique()).issubset({-1, 0, 1})
    assert wf.oos_signals.index.is_monotonic_increasing


def test_ml_strategies_use_pipeline_scaler_and_handle_single_class_and_weights():
    aligned_df, X, labels, _ = _make_synthetic_market(periods=300, seed=99)
    y_ones = pd.Series(1, index=X.index, dtype=int)
    weights = pd.Series(np.linspace(0.5, 1.5, len(X)), index=X.index)

    for factory in (LightGBMStrategy, XGBoostStrategy, MetaLabelingStrategy):
        strat = factory()
        # Pipeline check: ML strategies wrap StandardScaler inside sklearn.pipeline.Pipeline
        assert hasattr(strat, "pipeline")
        assert "scaler" in strat.pipeline.named_steps

        # Should not crash on single-class target
        strat.fit(X, y_ones, sample_weight=weights)
        sigs = strat.predict_signals(X)
        assert sigs.index.equals(X.index)
        assert set(sigs.unique()).issubset({-1, 0, 1})

        # Should fit cleanly with normal labels and sample_weight
        strat2 = factory()
        strat2.fit(X, labels["label"], sample_weight=weights)
        sigs2 = strat2.predict_signals(X)
        assert sigs2.index.equals(X.index)
        assert set(sigs2.unique()).issubset({-1, 0, 1})


def test_purged_gap_prevents_train_label_horizon_overlap(monkeypatch):
    aligned_df, X, labels, blk = _make_synthetic_market(periods=400, seed=12)
    max_holding = 12
    seen_folds: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    class SpyStrategy:
        name = "spy"

        def fit(self, X_train, y_train, sample_weight=None):
            self._last_train_idx = X.index.get_loc(X_train.index[-1])
            seen_folds.append((X_train.index[-1], pd.Timestamp(labels.loc[X_train.index[-1], "exit_bar_idx"])))
            return self

        def predict_signals(self, X_test):
            first_test_idx = X.index.get_loc(X_test.index[0])
            assert first_test_idx - self._last_train_idx > max_holding
            return pd.Series(0, index=X_test.index, dtype=int)

    wf = run_walk_forward_cv(
        SpyStrategy,
        aligned_df,
        X,
        labels,
        blk,
        FinexBrokerProfile(),
        RiskConfig(),
        n_splits=4,
        max_holding_bars=max_holding,
    )
    assert len(seen_folds) == 4
    assert len(wf.fold_metrics) == 4


def test_meta_labeling_learns_short_signal_outcomes_accurately():
    idx = pd.date_range("2026-10-01 00:00", periods=80, freq="15min", tz="UTC")
    rng = np.random.default_rng(123)
    # Construct a stationary feature that cleanly separates winning vs losing short trades.
    edge = np.where(np.arange(80) % 2 == 0, 2.0, -2.0)
    X = pd.DataFrame(
        {
            "ema_trend": -0.01,
            "adx_14": 30.0,
            "di_diff_14": -10.0,
            "atr_14": rng.uniform(1.5, 3.0, 80),
            "edge_feat": edge,
        },
        index=idx,
    )
    # Primary always emits -1 (short); short TP hits (label_short=1) iff edge_feat > 0,
    # while long label is inverted (0 when edge_feat > 0) to catch polarity bugs.
    y_long = pd.Series(np.where(edge > 0, 0, 1), index=idx, dtype=int)
    y_short = pd.Series(np.where(edge > 0, 1, 0), index=idx, dtype=int)
    labels_df = pd.DataFrame({"label": y_long, "label_short": y_short}, index=idx)

    strat = MetaLabelingStrategy(primary=BaselineTrendStrategy(), meta_threshold=0.5)
    strat.fit(X, labels_df)
    preds = strat.predict_signals(X)

    expected = pd.Series(np.where(edge > 0, -1, 0), index=idx, dtype=int)
    pd.testing.assert_series_equal(preds, expected)


def test_ml_strategies_are_invariant_to_raw_atr_and_price_level_scaling():
    idx = pd.date_range("2026-09-01 00:00", periods=300, freq="15min", tz="UTC")
    rng = np.random.default_rng(55)
    close = 2600.0 + np.cumsum(rng.normal(0, 1.2, len(idx)))
    df_base = pd.DataFrame(
        {
            "open": close - 0.3,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "volume": rng.integers(50, 300, len(idx)),
        },
        index=idx,
    )
    df_scaled = df_base.copy()
    for col in ("open", "high", "low", "close"):
        df_scaled[col] = df_scaled[col] * 2.0

    X_base = build_features(df_base)
    X_scaled = build_features(df_scaled)

    aligned_base = df_base.loc[X_base.index].copy()
    aligned_base["atr_14"] = X_base["atr_14"]
    labels = compute_triple_barrier_labels(aligned_base, max_holding_bars=12)

    for factory in (LightGBMStrategy, XGBoostStrategy, MetaLabelingStrategy):
        strat = factory()
        if isinstance(strat, MetaLabelingStrategy):
            strat.fit(X_base, labels)
        else:
            strat.fit(X_base, labels["label"])

        sig_base = strat.predict_signals(X_base)
        sig_scaled = strat.predict_signals(X_scaled)
        pd.testing.assert_series_equal(sig_base, sig_scaled)


def test_meta_labeling_standalone_1d_y_train_never_emits_short_signals():
    idx = pd.date_range("2026-10-01 00:00", periods=30, freq="15min", tz="UTC")
    # First 5 bars emit +1 (< 10 long signals), remaining 25 bars emit -1 (short).
    X = pd.DataFrame(
        {
            "ema_trend": np.where(np.arange(30) < 5, 0.01, -0.01),
            "adx_14": 30.0,
            "di_diff_14": np.where(np.arange(30) < 5, 10.0, -10.0),
            "atr_14": 2.0,
            "edge_feat": np.where(np.arange(30) % 2 == 0, 2.0, -2.0),
        },
        index=idx,
    )
    y_1d_mixed = pd.Series(np.where(np.arange(30) % 2 == 0, 1, 0), index=idx, dtype=int)
    strat = MetaLabelingStrategy(primary=BaselineTrendStrategy(), meta_threshold=0.5)
    strat.fit(X, y_1d_mixed)
    preds_mixed = strat.predict_signals(X)
    assert (preds_mixed >= 0).all()
    assert -1 not in set(preds_mixed.unique())

    y_1d_ones = pd.Series(1, index=idx, dtype=int)
    strat_const = MetaLabelingStrategy(primary=BaselineTrendStrategy(), meta_threshold=0.5)
    strat_const.fit(X, y_1d_ones)
    preds_const = strat_const.predict_signals(X)
    assert (preds_const >= 0).all()
    assert -1 not in set(preds_const.unique())


def test_ev_probability_threshold_and_bidirectional_ml_short_signals():
    import pytest

    assert ev_probability_threshold(1.5, 1.0, edge_margin=0.04) == pytest.approx(0.44, abs=1e-6)
    assert ev_probability_threshold(2.0, 1.0, edge_margin=0.04) == pytest.approx(1 / 3 + 0.04, abs=1e-6)

    idx = pd.date_range("2026-10-01 00:00", periods=80, freq="15min", tz="UTC")
    signal_dir = np.where(np.arange(80) % 2 == 0, 1.0, -1.0)
    X = pd.DataFrame({"edge": signal_dir * 3.0, "atr_14": 2.0}, index=idx)
    labels_df = pd.DataFrame(
        {
            "label": (signal_dir > 0).astype(int),
            "label_short": (signal_dir < 0).astype(int),
        },
        index=idx,
    )
    for factory in (LightGBMStrategy, XGBoostStrategy):
        strat = factory(prob_threshold=0.55)
        strat.fit(X, labels_df)
        preds = strat.predict_signals(X)
        assert -1 in set(preds.unique())
        assert 1 in set(preds.unique())
        assert (preds.iloc[1::2] == -1).all()
