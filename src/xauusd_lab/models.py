"""Candidate strategies and purged walk-forward evaluator."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from xauusd_lab.backtester import compute_metrics, simulate_strategy
from xauusd_lab.config import FinexBrokerProfile, RiskConfig


_NON_STATIONARY_COLS = ("atr_14",)


def _feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Return stationary ML feature matrix with raw dollar ATR excluded."""
    return X.drop(columns=list(_NON_STATIONARY_COLS), errors="ignore")


def ev_probability_threshold(tp_mult: float, sl_mult: float, edge_margin: float = 0.04) -> float:
    """Return breakeven win probability plus an edge margin for a TP/SL ratio."""
    if tp_mult <= 0.0 or sl_mult <= 0.0:
        raise ValueError("tp_mult and sl_mult must be > 0")
    return float(sl_mult / (tp_mult + sl_mult) + edge_margin)


@runtime_checkable
class CandidateStrategy(Protocol):
    """Protocol implemented by all rule-based and ML candidate strategies."""

    name: str

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: pd.Series | np.ndarray | None = None,
    ) -> CandidateStrategy:
        """Fit strategy state on training fold data."""

    def predict_signals(self, X: pd.DataFrame) -> pd.Series:
        """Return trading signals in {-1, 0, 1} indexed by ``X.index``."""


class BaselineTrendStrategy:
    """Causal trend-following baseline using EMA spread, ADX, and DI spread."""

    name: str = "baseline_trend"

    def __init__(self, adx_threshold: float = 20.0) -> None:
        self.adx_threshold = adx_threshold

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: pd.Series | np.ndarray | None = None,
    ) -> BaselineTrendStrategy:
        return self

    def predict_signals(self, X: pd.DataFrame) -> pd.Series:
        long_cond = (
            (X["ema_trend"] > 0.0)
            & (X["adx_14"] >= self.adx_threshold)
            & (X["di_diff_14"] > 0.0)
        )
        short_cond = (
            (X["ema_trend"] < 0.0)
            & (X["adx_14"] >= self.adx_threshold)
            & (X["di_diff_14"] < 0.0)
        )
        signals = np.where(long_cond, 1, np.where(short_cond, -1, 0))
        return pd.Series(signals, index=X.index, dtype=int)


class BaselineMeanReversionStrategy:
    """Causal mean-reversion baseline using Bollinger z-score and RSI."""

    name: str = "baseline_mean_reversion"

    def __init__(
        self,
        bb_z_threshold: float = 1.5,
        rsi_low: float = 35.0,
        rsi_high: float = 65.0,
    ) -> None:
        self.bb_z_threshold = bb_z_threshold
        self.rsi_low = rsi_low
        self.rsi_high = rsi_high

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: pd.Series | np.ndarray | None = None,
    ) -> BaselineMeanReversionStrategy:
        return self

    def predict_signals(self, X: pd.DataFrame) -> pd.Series:
        long_cond = (X["bb_z_20"] <= -self.bb_z_threshold) & (X["rsi_14"] <= self.rsi_low)
        short_cond = (X["bb_z_20"] >= self.bb_z_threshold) & (X["rsi_14"] >= self.rsi_high)
        signals = np.where(long_cond, 1, np.where(short_cond, -1, 0))
        return pd.Series(signals, index=X.index, dtype=int)


class _BaseBinaryMLStrategy:
    """Shared Pipeline(StandardScaler -> Classifier) wrapper with single-class guard."""

    name: str = "base_ml"

    def __init__(self, estimator: Any, prob_threshold: float = 0.50) -> None:
        self.prob_threshold = prob_threshold
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
        self.pipeline_short = Pipeline([("scaler", StandardScaler()), ("clf", copy.deepcopy(estimator))])
        self._constant_class: int | None = None
        self._constant_short_class: int | None = None
        self._bidirectional: bool = False
        self._allow_short: bool = True

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | np.ndarray | None = None,
    ) -> _BaseBinaryMLStrategy:
        X_feats = _feature_frame(X_train)
        fit_params: dict[str, Any] = {}
        if sample_weight is not None:
            fit_params["clf__sample_weight"] = np.asarray(sample_weight, dtype=float)

        if isinstance(y_train, pd.DataFrame) and "label_short" in y_train.columns:
            self._bidirectional = True
            y_long = np.asarray(y_train["label"], dtype=int)
            y_short = np.asarray(y_train["label_short"], dtype=int)
        else:
            self._bidirectional = False
            y_long = np.asarray(y_train["label"] if isinstance(y_train, pd.DataFrame) else y_train, dtype=int)
            y_short = None

        unique_long = np.unique(y_long)
        if len(unique_long) < 2:
            self._constant_class = int(unique_long[0]) if len(unique_long) == 1 else 0
        else:
            self._constant_class = None
            self.pipeline.fit(X_feats, y_long, **fit_params)

        if y_short is not None:
            unique_short = np.unique(y_short)
            if len(unique_short) < 2:
                self._constant_short_class = int(unique_short[0]) if len(unique_short) == 1 else 0
            else:
                self._constant_short_class = None
                self.pipeline_short.fit(X_feats, y_short, **fit_params)
        else:
            self._constant_short_class = 0
        return self

    def predict_probabilities(self, X: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        if X.empty:
            empty = pd.Series(dtype=float, index=X.index)
            return empty, empty

        X_feats = _feature_frame(X)
        if self._constant_class is not None:
            p_long = np.full(len(X), 1.0 if self._constant_class == 1 else 0.0)
        else:
            p_long = self.pipeline.predict_proba(X_feats)[:, 1]

        if not self._bidirectional:
            p_short = np.zeros(len(X), dtype=float)
        elif self._constant_short_class is not None:
            p_short = np.full(len(X), 1.0 if self._constant_short_class == 1 else 0.0)
        else:
            p_short = self.pipeline_short.predict_proba(X_feats)[:, 1]

        return (
            pd.Series(p_long, index=X.index, dtype=float),
            pd.Series(p_short, index=X.index, dtype=float),
        )

    def predict_signals(self, X: pd.DataFrame) -> pd.Series:
        if X.empty:
            return pd.Series(dtype=int, index=X.index)

        X_feats = _feature_frame(X)
        if self._constant_class is not None:
            p_long = np.full(len(X), 1.0 if self._constant_class == 1 else 0.0)
        else:
            p_long = self.pipeline.predict_proba(X_feats)[:, 1]

        if not self._bidirectional:
            signals = np.where(p_long >= self.prob_threshold, 1, 0)
            return pd.Series(signals, index=X.index, dtype=int)

        if self._constant_short_class is not None:
            p_short = np.full(len(X), 1.0 if self._constant_short_class == 1 else 0.0)
        else:
            p_short = self.pipeline_short.predict_proba(X_feats)[:, 1]

        signals = np.where(
            (p_long >= self.prob_threshold) & (p_long > p_short),
            1,
            np.where((p_short >= self.prob_threshold) & (p_short > p_long), -1, 0),
        )
        return pd.Series(signals, index=X.index, dtype=int)


class LightGBMStrategy(_BaseBinaryMLStrategy):
    """LightGBM binary classifier inside an anti-leakage sklearn Pipeline."""

    name: str = "lightgbm"

    def __init__(self, prob_threshold: float = 0.50, random_state: int = 42) -> None:
        clf = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=4,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=random_state,
            verbosity=-1,
        )
        super().__init__(estimator=clf, prob_threshold=prob_threshold)


class XGBoostStrategy(_BaseBinaryMLStrategy):
    """XGBoost binary classifier inside an anti-leakage sklearn Pipeline."""

    name: str = "xgboost"

    def __init__(self, prob_threshold: float = 0.50, random_state: int = 42) -> None:
        clf = XGBClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
        super().__init__(estimator=clf, prob_threshold=prob_threshold)


class MetaLabelingStrategy:
    """Two-stage meta-labeling: primary signal generator + Pipeline(StandardScaler, LogisticRegression)."""

    name: str = "meta_labeling"

    def __init__(
        self,
        primary: CandidateStrategy | None = None,
        meta_threshold: float = 0.50,
        random_state: int = 42,
    ) -> None:
        self.primary: CandidateStrategy = primary if primary is not None else BaselineTrendStrategy()
        self.meta_threshold = meta_threshold
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
            ]
        )
        self._constant_class: int | None = None
        self._allow_short: bool = True

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | pd.DataFrame,
        sample_weight: pd.Series | np.ndarray | None = None,
        y_short: pd.Series | None = None,
    ) -> MetaLabelingStrategy:
        has_short_labels = False
        if isinstance(y_train, pd.DataFrame):
            y_long = pd.Series(y_train["label"], index=X_train.index, dtype=int)
            if "label_short" in y_train.columns:
                y_short_series = pd.Series(y_train["label_short"], index=X_train.index, dtype=int)
                has_short_labels = True
            else:
                y_short_series = y_long
        else:
            y_long = pd.Series(y_train, index=X_train.index, dtype=int)
            if y_short is not None:
                y_short_series = pd.Series(y_short, index=X_train.index, dtype=int)
                has_short_labels = True
            else:
                y_short_series = y_long

        self._allow_short = has_short_labels
        self.primary.fit(X_train, y_long, sample_weight=sample_weight)
        primary_sig = self.primary.predict_signals(X_train).reindex(X_train.index).fillna(0).astype(int)
        primary_sig_for_fit = primary_sig if has_short_labels else primary_sig.where(primary_sig == 1, 0)
        X_meta = _feature_frame(X_train).assign(_primary_signal=primary_sig_for_fit.astype(float))

        if has_short_labels:
            active_mask = primary_sig != 0
            y_series = y_long.where(primary_sig >= 0, y_short_series)
        else:
            # Without short labels, only long primary signals can be meta-labeled safely.
            active_mask = primary_sig == 1
            y_series = y_long

        weights_arr = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

        if int(active_mask.sum()) >= 10 and y_series.loc[active_mask].nunique() >= 2:
            X_fit = X_meta.loc[active_mask]
            y_fit = y_series.loc[active_mask].to_numpy(dtype=int)
            w_fit = weights_arr[active_mask.to_numpy()] if weights_arr is not None else None
        elif y_series.nunique() >= 2:
            X_fit = X_meta
            y_fit = y_series.to_numpy(dtype=int)
            w_fit = weights_arr
        else:
            if int(active_mask.sum()) > 0:
                self._constant_class = int(y_series.loc[active_mask].iloc[0])
            elif len(y_series) > 0:
                self._constant_class = int(y_series.iloc[0])
            else:
                self._constant_class = 0
            return self

        self._constant_class = None
        fit_params: dict[str, Any] = {}
        if w_fit is not None:
            fit_params["clf__sample_weight"] = w_fit
        self.pipeline.fit(X_fit, y_fit, **fit_params)
        return self

    def predict_signals(self, X: pd.DataFrame) -> pd.Series:
        if X.empty:
            return pd.Series(dtype=int, index=X.index)

        primary_sig = self.primary.predict_signals(X).reindex(X.index).fillna(0).astype(int)
        if not self._allow_short:
            primary_sig = primary_sig.where(primary_sig == 1, 0)
        if self._constant_class is not None:
            if self._constant_class == 1 and 1.0 >= self.meta_threshold:
                return primary_sig
            return pd.Series(0, index=X.index, dtype=int)

        X_meta = _feature_frame(X).assign(_primary_signal=primary_sig.astype(float))
        probs = self.pipeline.predict_proba(X_meta)[:, 1]
        keep = (primary_sig != 0) & (probs >= self.meta_threshold)
        return primary_sig.where(keep, 0).astype(int)


@dataclass(frozen=True)
class WalkForwardResult:
    """Aggregated out-of-sample results from purged walk-forward evaluation."""

    strategy_name: str
    fold_metrics: list[dict[str, float]]
    fold_expectancies: list[float]
    oos_signals: pd.Series


def run_walk_forward_cv(
    strategy_factory: Callable[[], CandidateStrategy],
    df_m15: pd.DataFrame,
    X: pd.DataFrame,
    labels_df: pd.DataFrame,
    blackout_mask: pd.Series,
    broker: FinexBrokerProfile,
    risk: RiskConfig,
    n_splits: int = 5,
    max_holding_bars: int = 24,
    initial_balance: float = 100.0,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.0,
) -> WalkForwardResult:
    """Evaluate a strategy using purged TimeSeriesSplit walk-forward CV.

    Uses ``TimeSeriesSplit(n_splits=n_splits, gap=max_holding_bars)`` so that
    no training label horizon overlaps with any out-of-sample test fold.
    """
    if len(X) != len(labels_df) or not X.index.equals(labels_df.index):
        raise ValueError("X and labels_df must share the exact same index")
    if max_holding_bars < 1:
        raise ValueError("max_holding_bars must be >= 1")

    atr_series = X["atr_14"] if "atr_14" in X.columns else df_m15.loc[X.index, "atr_14"]
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=max_holding_bars)

    fold_metrics: list[dict[str, float]] = []
    fold_expectancies: list[float] = []
    oos_parts: list[pd.Series] = []
    strategy_name = strategy_factory().name

    for train_idx, test_idx in tscv.split(X):
        X_train = X.iloc[train_idx]
        y_train = labels_df["label"].iloc[train_idx]
        X_test = X.iloc[test_idx]

        strategy = strategy_factory()
        strategy_name = strategy.name
        if isinstance(strategy, (_BaseBinaryMLStrategy, MetaLabelingStrategy)) and "label_short" in labels_df.columns:
            strategy.fit(X_train, labels_df.iloc[train_idx])
        else:
            strategy.fit(X_train, y_train)

        fold_signals = strategy.predict_signals(X_test).reindex(X_test.index).fillna(0).astype(int)
        oos_parts.append(fold_signals)

        df_test = df_m15.loc[X_test.index]
        atr_test = atr_series.loc[X_test.index]
        blk_test = blackout_mask.reindex(X_test.index).fillna(False)

        bt_result = simulate_strategy(
            df=df_test,
            signals=fold_signals,
            atr=atr_test,
            blackout_mask=blk_test,
            initial_balance=initial_balance,
            broker=broker,
            risk=risk,
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
            max_holding_bars=max_holding_bars,
        )
        metrics = compute_metrics(bt_result)
        fold_metrics.append(metrics)
        fold_expectancies.append(metrics["expectancy_usd"])

    oos_signals = (
        pd.concat(oos_parts).sort_index()
        if oos_parts
        else pd.Series(dtype=int, index=X.index[:0])
    )
    return WalkForwardResult(
        strategy_name=strategy_name,
        fold_metrics=fold_metrics,
        fold_expectancies=fold_expectancies,
        oos_signals=oos_signals,
    )
