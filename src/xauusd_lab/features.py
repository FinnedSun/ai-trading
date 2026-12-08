"""Causal, stationary multi-family feature engineering for XAU/USD."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xauusd_lab.data import align_higher_timeframe


def _safe_div(
    numerator: pd.Series | np.ndarray,
    denominator: pd.Series | np.ndarray,
    fill: float = 0.0,
) -> pd.Series:
    """Element-wise division returning ``fill`` where denominator is zero or non-finite."""
    num = pd.Series(numerator, dtype=float)
    den = pd.Series(denominator, index=num.index, dtype=float)
    valid = np.isfinite(den) & (den != 0.0)
    out = pd.Series(fill, index=num.index, dtype=float)
    out.loc[valid] = num.loc[valid] / den.loc[valid]
    return out.replace([np.inf, -np.inf], fill)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Causal Wilder-smoothed Average True Range."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Causal Wilder-smoothed Relative Strength Index in [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = _safe_div(avg_gain, avg_loss, fill=0.0)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When both avg_gain and avg_loss are 0 (flat market), RSI is neutral (50.0).
    flat_mask = (avg_gain == 0.0) & (avg_loss == 0.0)
    rsi = rsi.where(~flat_mask, 50.0)
    # When avg_loss is 0 and avg_gain > 0, RSI is 100.0.
    pure_gain_mask = (avg_loss == 0.0) & (avg_gain > 0.0)
    return rsi.where(~pure_gain_mask, 100.0)


def _compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series]:
    """Causal ADX and directional spread (DI+ - DI-)."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )

    atr = _compute_atr(df, period=period)
    plus_di = 100.0 * _safe_div(
        plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean(),
        atr,
        fill=0.0,
    )
    minus_di = 100.0 * _safe_div(
        minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean(),
        atr,
        fill=0.0,
    )
    dx = 100.0 * _safe_div((plus_di - minus_di).abs(), plus_di + minus_di, fill=0.0)
    dx = dx.where(atr.notna(), np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return adx, plus_di - minus_di


def _compute_htf_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute compact stationary features on a higher-timeframe OHLCV DataFrame."""
    close = df["close"].astype(float)
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    atr_14 = _compute_atr(df, period=14)
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    std_20 = close.rolling(window=20, min_periods=20).std(ddof=0)

    htf = pd.DataFrame(
        {
            "ema20_ratio": _safe_div(close - ema_20, close),
            "ema50_ratio": _safe_div(close - ema_50, close),
            "ema_trend": _safe_div(ema_20 - ema_50, ema_50),
            "rsi_14": _compute_rsi(close, period=14),
            "atr_pct_14": _safe_div(atr_14, close),
            "roc_5": close.pct_change(periods=5).replace([np.inf, -np.inf], 0.0),
            "bb_z_20": _safe_div(close - sma_20, std_20),
        },
        index=df.index,
    )
    return htf.dropna()


def build_features(
    df_m15: pd.DataFrame,
    df_h1: pd.DataFrame | None = None,
    df_h4: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal, stationary multi-family features plus raw ``atr_14``.

    Families included:
    - Trend: EMA/SMA price ratios, EMA spread, ADX, DI spread, Donchian position
    - Momentum: RSI(14), close-normalized MACD (line, signal, hist), ROC(5, 12)
    - Volatility & Candle Structure: raw ``atr_14``, ``atr_pct_14``, Bollinger width & z-score,
      body/wick ratios, bar-range to ATR ratio
    - Cyclical Session Time: London/NY session flags, ``hour_sin``, ``hour_cos``
    - Optional causal Higher-Timeframe (H1/H4) stationary features via ``align_higher_timeframe``
    """
    if df_m15.empty:
        return pd.DataFrame(index=df_m15.index, dtype=float)

    open_ = df_m15["open"].astype(float)
    high = df_m15["high"].astype(float)
    low = df_m15["low"].astype(float)
    close = df_m15["close"].astype(float)

    # Trend
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    adx_14, di_diff_14 = _compute_adx(df_m15, period=14)
    donchian_high_20 = high.rolling(window=20, min_periods=20).max()
    donchian_low_20 = low.rolling(window=20, min_periods=20).min()
    donchian_range = donchian_high_20 - donchian_low_20
    donchian_pos_20 = _safe_div(close - donchian_low_20, donchian_range, fill=0.5)

    # Momentum
    rsi_14 = _compute_rsi(close, period=14)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    roc_5 = close.pct_change(periods=5).replace([np.inf, -np.inf], 0.0)
    roc_12 = close.pct_change(periods=12).replace([np.inf, -np.inf], 0.0)

    # Volatility & Candle Structure
    atr_14 = _compute_atr(df_m15, period=14)
    atr_pct_14 = _safe_div(atr_14, close)
    std_20 = close.rolling(window=20, min_periods=20).std(ddof=0)
    bb_width_20 = _safe_div(2.0 * std_20, sma_20)
    bb_z_20 = _safe_div(close - sma_20, std_20)

    bar_range = high - low
    body_ratio = _safe_div(close - open_, bar_range)
    upper_wick_ratio = _safe_div(high - np.maximum(open_, close), bar_range)
    lower_wick_ratio = _safe_div(np.minimum(open_, close) - low, bar_range)
    range_atr_ratio = _safe_div(bar_range, atr_14)

    # Volatility Regime, SMC Structure & Short-Horizon Returns
    atr_pct_rank_50 = atr_pct_14.rolling(window=50, min_periods=50).rank(pct=True)
    swing_high_dist_20 = _safe_div(close - donchian_high_20, atr_14)
    swing_low_dist_20 = _safe_div(close - donchian_low_20, atr_14)
    bull_fvg = np.maximum(0.0, low - high.shift(2))
    bear_fvg = np.maximum(0.0, low.shift(2) - high)
    fvg_imbalance = _safe_div(bull_fvg - bear_fvg, atr_14)
    ret_1 = np.log(close / close.shift(1)).replace([np.inf, -np.inf], 0.0)
    ret_3 = np.log(close / close.shift(3)).replace([np.inf, -np.inf], 0.0)
    ret_6 = np.log(close / close.shift(6)).replace([np.inf, -np.inf], 0.0)

    # Cyclical Session Time (UTC)
    dt_idx = pd.DatetimeIndex(pd.to_datetime(df_m15.index))
    if dt_idx.tz is None:
        dt_idx = dt_idx.tz_localize("UTC")
    else:
        dt_idx = dt_idx.tz_convert("UTC")
    hour_frac = dt_idx.hour + dt_idx.minute / 60.0
    session_london = pd.Series(
        ((dt_idx.hour >= 7) & (dt_idx.hour < 16)).astype(float),
        index=df_m15.index,
    )
    session_ny = pd.Series(
        ((dt_idx.hour >= 12) & (dt_idx.hour < 21)).astype(float),
        index=df_m15.index,
    )
    hour_sin = pd.Series(np.sin(2.0 * np.pi * hour_frac / 24.0), index=df_m15.index)
    hour_cos = pd.Series(np.cos(2.0 * np.pi * hour_frac / 24.0), index=df_m15.index)

    features = pd.DataFrame(
        {
            "ema20_ratio": _safe_div(close - ema_20, close),
            "ema50_ratio": _safe_div(close - ema_50, close),
            "ema_trend": _safe_div(ema_20 - ema_50, ema_50),
            "sma20_ratio": _safe_div(close - sma_20, close),
            "adx_14": adx_14,
            "di_diff_14": di_diff_14,
            "donchian_pos_20": donchian_pos_20,
            "rsi_14": rsi_14,
            "macd_norm": _safe_div(macd_line, close),
            "macd_signal_norm": _safe_div(macd_signal, close),
            "macd_hist_norm": _safe_div(macd_hist, close),
            "roc_5": roc_5,
            "roc_12": roc_12,
            "atr_14": atr_14,
            "atr_pct_14": atr_pct_14,
            "atr_pct_rank_50": atr_pct_rank_50,
            "bb_width_20": bb_width_20,
            "bb_z_20": bb_z_20,
            "body_ratio": body_ratio,
            "upper_wick_ratio": upper_wick_ratio,
            "lower_wick_ratio": lower_wick_ratio,
            "range_atr_ratio": range_atr_ratio,
            "swing_high_dist_20": swing_high_dist_20,
            "swing_low_dist_20": swing_low_dist_20,
            "fvg_imbalance": fvg_imbalance,
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_6": ret_6,
            "session_london": session_london,
            "session_ny": session_ny,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
        },
        index=df_m15.index,
    )

    if df_h1 is not None and not df_h1.empty:
        h1_feats = _compute_htf_features(df_h1)
        aligned_h1 = align_higher_timeframe(df_m15, h1_feats, prefix="h1")
        features = pd.concat([features, aligned_h1], axis=1)

    if df_h4 is not None and not df_h4.empty:
        h4_feats = _compute_htf_features(df_h4)
        aligned_h4 = align_higher_timeframe(df_m15, h4_feats, prefix="h4")
        features = pd.concat([features, aligned_h4], axis=1)

    features = features.replace([np.inf, -np.inf], np.nan).dropna()
    return features.astype(float)
