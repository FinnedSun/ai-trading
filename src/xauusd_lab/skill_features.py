"""Causal feature engineering from the 4 trading skills (SMC, Candlestick, Technical-Basic, Volatility).

All features are strictly backward-looking (causal) so they can be safely tested
in walk-forward backtests without lookahead leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(num: pd.Series, denom: pd.Series) -> pd.Series:
    return (num / denom.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _compute_smc_features(df: pd.DataFrame, swing_length: int = 10) -> pd.DataFrame:
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    # Causal swing highs/lows: prior N bars excluding current bar
    prior_swing_high = high.shift(1).rolling(window=swing_length, min_periods=swing_length).max()
    prior_swing_low = low.shift(1).rolling(window=swing_length, min_periods=swing_length).min()

    break_up = (close > prior_swing_high).fillna(False)
    break_dn = (close < prior_swing_low).fillna(False)

    # Track market structure direction causally: +1 bullish, -1 bearish
    structure = np.zeros(len(df), dtype=float)
    bos_bull = np.zeros(len(df), dtype=float)
    bos_bear = np.zeros(len(df), dtype=float)
    choch_bull = np.zeros(len(df), dtype=float)
    choch_bear = np.zeros(len(df), dtype=float)

    curr_dir = 0.0
    bu_arr = break_up.to_numpy()
    bd_arr = break_dn.to_numpy()
    for i in range(len(df)):
        if bu_arr[i]:
            if curr_dir == -1.0:
                choch_bull[i] = 1.0
            else:
                bos_bull[i] = 1.0
            curr_dir = 1.0
        elif bd_arr[i]:
            if curr_dir == 1.0:
                choch_bear[i] = 1.0
            else:
                bos_bear[i] = 1.0
            curr_dir = -1.0
        structure[i] = curr_dir

    # Causal Order Block distance: last opposite-colored candle before a break
    is_bear_candle = (close < open_).to_numpy()
    is_bull_candle = (close > open_).to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr_14.to_numpy()

    bull_ob_lvl = np.full(len(df), np.nan)
    bear_ob_lvl = np.full(len(df), np.nan)
    last_bull_ob = np.nan
    last_bear_ob = np.nan
    last_bear_candle_low = np.nan
    last_bull_candle_high = np.nan

    for i in range(len(df)):
        if is_bear_candle[i]:
            last_bear_candle_low = low_arr[i]
        if is_bull_candle[i]:
            last_bull_candle_high = high_arr[i]
        if bu_arr[i] and not np.isnan(last_bear_candle_low):
            last_bull_ob = last_bear_candle_low
        if bd_arr[i] and not np.isnan(last_bull_candle_high):
            last_bear_ob = last_bull_candle_high
        bull_ob_lvl[i] = last_bull_ob
        bear_ob_lvl[i] = last_bear_ob

    smc_ob_bull_dist = pd.Series(
        np.where(
            np.isnan(bull_ob_lvl) | np.isnan(atr_arr) | (atr_arr <= 0),
            0.0,
            (close_arr - bull_ob_lvl) / atr_arr,
        ),
        index=df.index,
    )
    smc_ob_bear_dist = pd.Series(
        np.where(
            np.isnan(bear_ob_lvl) | np.isnan(atr_arr) | (atr_arr <= 0),
            0.0,
            (bear_ob_lvl - close_arr) / atr_arr,
        ),
        index=df.index,
    )

    bull_fvg = (low > high.shift(2)).astype(float)
    bear_fvg = (low.shift(2) > high).astype(float)
    smc_signal = np.where(
        ((bos_bull > 0) | (choch_bull > 0)) & (bull_fvg.to_numpy() > 0),
        1.0,
        np.where(
            ((bos_bear > 0) | (choch_bear > 0)) & (bear_fvg.to_numpy() > 0),
            -1.0,
            0.0,
        ),
    )

    return pd.DataFrame(
        {
            "smc_structure_dir": structure,
            "smc_bos_bull": bos_bull,
            "smc_bos_bear": bos_bear,
            "smc_choch_bull": choch_bull,
            "smc_choch_bear": choch_bear,
            "smc_ob_bull_dist": smc_ob_bull_dist,
            "smc_ob_bear_dist": smc_ob_bear_dist,
            "smc_signal": smc_signal,
        },
        index=df.index,
    )


def _compute_candlestick_features(
    df: pd.DataFrame,
    body_pct: float = 0.1,
    shadow_ratio: float = 2.0,
) -> pd.DataFrame:
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)

    rng = (h - l).replace(0.0, np.nan)
    body = (c - o).abs()
    body_ratio = (body / rng).fillna(0.0)
    upper_shadow = h - np.maximum(o, c)
    lower_shadow = np.minimum(o, c) - l
    is_bull = c > o
    is_bear = c < o

    sma_10 = c.rolling(10, min_periods=5).mean()
    uptrend = c.shift(1) > sma_10.shift(1)
    downtrend = c.shift(1) < sma_10.shift(1)

    # Single-candle patterns
    doji = (body_ratio <= body_pct).astype(float)
    spinning_top = (
        (body_ratio > body_pct)
        & (body_ratio <= 0.3)
        & (upper_shadow >= body)
        & (lower_shadow >= body)
    ).astype(float)
    hammer = (
        downtrend
        & (body > 0)
        & (lower_shadow >= shadow_ratio * body)
        & (upper_shadow <= 0.3 * body)
    ).astype(float)
    inverted_hammer = (
        downtrend
        & (body > 0)
        & (upper_shadow >= shadow_ratio * body)
        & (lower_shadow <= 0.3 * body)
    ).astype(float)
    shooting_star = (
        uptrend
        & (body > 0)
        & (upper_shadow >= shadow_ratio * body)
        & (lower_shadow <= 0.3 * body)
    ).astype(float)

    # Double-candle patterns
    bull_engulf = (
        is_bear.shift(1, fill_value=False)
        & is_bull
        & (o <= c.shift(1))
        & (c >= o.shift(1))
    ).astype(float)
    bear_engulf = (
        is_bull.shift(1, fill_value=False)
        & is_bear
        & (o >= c.shift(1))
        & (c <= o.shift(1))
    ).astype(float)
    bull_harami = (
        is_bear.shift(1, fill_value=False)
        & is_bull
        & (o >= c.shift(1))
        & (c <= o.shift(1))
    ).astype(float)
    bear_harami = (
        is_bull.shift(1, fill_value=False)
        & is_bear
        & (o <= c.shift(1))
        & (c >= o.shift(1))
    ).astype(float)
    mid_prev = (o.shift(1) + c.shift(1)) / 2.0
    piercing = (
        is_bear.shift(1, fill_value=False)
        & is_bull
        & (o < l.shift(1))
        & (c > mid_prev)
        & (c < o.shift(1))
    ).astype(float)
    dark_cloud = (
        is_bull.shift(1, fill_value=False)
        & is_bear
        & (o > h.shift(1))
        & (c < mid_prev)
        & (c > o.shift(1))
    ).astype(float)

    # Triple-candle patterns
    small_prev = body_ratio.shift(1, fill_value=1.0) <= 0.3
    morning_star = (
        is_bear.shift(2, fill_value=False)
        & small_prev
        & is_bull
        & (c > (o.shift(2) + c.shift(2)) / 2.0)
    ).astype(float)
    evening_star = (
        is_bull.shift(2, fill_value=False)
        & small_prev
        & is_bear
        & (c < (o.shift(2) + c.shift(2)) / 2.0)
    ).astype(float)
    three_white = (
        is_bull
        & is_bull.shift(1, fill_value=False)
        & is_bull.shift(2, fill_value=False)
        & (c > c.shift(1))
        & (c.shift(1) > c.shift(2))
    ).astype(float)
    three_black = (
        is_bear
        & is_bear.shift(1, fill_value=False)
        & is_bear.shift(2, fill_value=False)
        & (c < c.shift(1))
        & (c.shift(1) < c.shift(2))
    ).astype(float)

    bull_score = (
        hammer
        + inverted_hammer
        + bull_engulf
        + bull_harami
        + piercing
        + morning_star
        + three_white
    )
    bear_score = (
        shooting_star
        + bear_engulf
        + bear_harami
        + dark_cloud
        + evening_star
        + three_black
    )
    composite_score = bull_score - bear_score

    return pd.DataFrame(
        {
            "candle_doji": doji,
            "candle_spinning_top": spinning_top,
            "candle_hammer": hammer,
            "candle_shooting_star": shooting_star,
            "candle_bull_engulf": bull_engulf,
            "candle_bear_engulf": bear_engulf,
            "candle_bull_score": bull_score,
            "candle_bear_score": bear_score,
            "candle_composite_score": composite_score,
        },
        index=df.index,
    )


def _compute_technical_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].astype(float)
    vol = df["volume"].astype(float) if "volume" in df.columns else pd.Series(0.0, index=df.index)

    ema_12 = c.ewm(span=12, adjust=False).mean()
    ema_26 = c.ewm(span=26, adjust=False).mean()
    ema_12_26_diff = _safe_div(ema_12 - ema_26, c)

    direction = np.sign(c.diff().fillna(0.0))
    obv = (vol * direction).cumsum()
    obv_ma = obv.rolling(20, min_periods=20).mean()
    obv_std = obv.rolling(20, min_periods=20).std()
    obv_z_20 = _safe_div(obv - obv_ma, obv_std)
    obv_slope_5 = _safe_div(obv - obv.shift(5), vol.rolling(20, min_periods=5).mean() * 5.0)

    vol_ma = vol.rolling(20, min_periods=20).mean()
    vol_ratio_20 = _safe_div(vol, vol_ma)

    return pd.DataFrame(
        {
            "tech_ema_12_26_diff": ema_12_26_diff,
            "tech_obv_z_20": obv_z_20,
            "tech_obv_slope_5": obv_slope_5,
            "tech_vol_ratio_20": vol_ratio_20,
        },
        index=df.index,
    )


def _compute_volatility_skill_features(
    df: pd.DataFrame,
    hv_window: int = 20,
    lookback: int = 120,
) -> pd.DataFrame:
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)

    log_ret = np.log(c / c.shift(1)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    hv_20 = log_ret.rolling(hv_window, min_periods=hv_window).std() * np.sqrt(252.0)
    hv_pct_120 = hv_20.rolling(lookback, min_periods=lookback).rank(pct=True).fillna(0.5)

    hl_log = np.log((h / l.replace(0.0, np.nan)).clip(lower=1e-9))
    parkinson_20 = np.sqrt((hl_log**2).rolling(hv_window, min_periods=hv_window).mean() / (4.0 * np.log(2.0)))

    vol_regime_sig = np.where(
        hv_pct_120 < 0.20,
        1.0,
        np.where(hv_pct_120 > 0.80, -1.0, 0.0),
    )

    return pd.DataFrame(
        {
            "vol_hv_20": hv_20.fillna(0.0),
            "vol_hv_pct_120": hv_pct_120,
            "vol_parkinson_20": parkinson_20.fillna(0.0),
            "vol_regime_sig": vol_regime_sig,
        },
        index=df.index,
    )


def build_skill_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal features derived from smc, candlestick, technical-basic, and volatility skills."""
    smc_df = _compute_smc_features(df)
    candle_df = _compute_candlestick_features(df)
    tech_df = _compute_technical_basic_features(df)
    vol_df = _compute_volatility_skill_features(df)
    return pd.concat([smc_df, candle_df, tech_df, vol_df], axis=1)
