import pandas as pd

from xauusd_lab.labeling import compute_triple_barrier_labels


def test_triple_barrier_tie_breaks_conservatively_to_sl():
    idx = pd.date_range("2026-10-01 08:00", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [2600.0, 2600.0, 2600.0, 2600.0],
            "high": [2601.0, 2610.0, 2601.0, 2601.0],  # bar 1 hits BOTH TP (+4) and SL (-2)
            "low": [2599.0, 2595.0, 2599.0, 2599.0],
            "close": [2600.0, 2605.0, 2600.0, 2600.0],
            "atr_14": [2.0, 2.0, 2.0, 2.0],
        },
        index=idx,
    )
    labels = compute_triple_barrier_labels(df, tp_mult=2.0, sl_mult=1.0, max_holding_bars=2)
    assert labels.iloc[0]["label"] == 0
    assert labels.iloc[0]["barrier_hit"] == "sl"
    assert labels.iloc[0]["exit_bar_idx"] == 1


def test_triple_barrier_tp_hit_first():
    idx = pd.date_range("2026-10-01 08:00", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [2600.0, 2600.5, 2601.0, 2604.0, 2600.0],
            "high": [2601.0, 2602.0, 2605.0, 2605.0, 2601.0],  # bar 2 hits TP (2604)
            "low": [2599.0, 2599.5, 2600.0, 2595.0, 2599.0],   # bar 3 would hit SL
            "close": [2600.0, 2601.0, 2604.5, 2596.0, 2600.0],
            "atr_14": [2.0, 2.0, 2.0, 2.0, 2.0],
        },
        index=idx,
    )
    labels = compute_triple_barrier_labels(df, tp_mult=2.0, sl_mult=1.0, max_holding_bars=3)
    assert labels.iloc[0]["label"] == 1
    assert labels.iloc[0]["barrier_hit"] == "tp"
    assert labels.iloc[0]["exit_bar_idx"] == 2


def test_triple_barrier_sl_hit_first():
    idx = pd.date_range("2026-10-01 08:00", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [2600.0, 2599.5, 2602.0, 2604.0, 2600.0],
            "high": [2601.0, 2601.0, 2610.0, 2605.0, 2601.0],
            "low": [2599.0, 2597.5, 2599.0, 2599.0, 2599.0],  # bar 1 hits SL (2598)
            "close": [2600.0, 2598.0, 2605.0, 2604.0, 2600.0],
            "atr_14": [2.0, 2.0, 2.0, 2.0, 2.0],
        },
        index=idx,
    )
    labels = compute_triple_barrier_labels(df, tp_mult=2.0, sl_mult=1.0, max_holding_bars=3)
    assert labels.iloc[0]["label"] == 0
    assert labels.iloc[0]["barrier_hit"] == "sl"
    assert labels.iloc[0]["exit_bar_idx"] == 1


def test_triple_barrier_timeout_and_horizon_causality():
    idx = pd.date_range("2026-10-01 08:00", periods=6, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [2600.0] * 6,
            "high": [2601.0, 2601.0, 2601.0, 2610.0, 2610.0, 2610.0],
            "low": [2599.0] * 6,
            "close": [2600.0] * 6,
            "atr_14": [2.0] * 6,
        },
        index=idx,
    )
    labels = compute_triple_barrier_labels(df, tp_mult=2.0, sl_mult=1.0, max_holding_bars=2)
    # Bar 0 only looks at bars 1 and 2; bar 3's spike is outside max_holding_bars=2
    assert labels.iloc[0]["label"] == 0
    assert labels.iloc[0]["barrier_hit"] == "timeout"
    assert labels.iloc[0]["exit_bar_idx"] == 2


def test_triple_barrier_short_labels_and_conservative_tie_break():
    idx = pd.date_range("2026-10-01 08:00", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [2600.0, 2599.0, 2596.0, 2600.0, 2600.0],
            "high": [2601.0, 2601.0, 2598.0, 2605.0, 2601.0],
            "low": [2599.0, 2598.0, 2595.0, 2595.0, 2599.0],  # bar 2 hits short TP (2596)
            "close": [2600.0, 2599.0, 2596.0, 2600.0, 2600.0],
            "atr_14": [2.0, 2.0, 2.0, 2.0, 2.0],
        },
        index=idx,
    )
    labels = compute_triple_barrier_labels(df, tp_mult=2.0, sl_mult=1.0, max_holding_bars=3)
    assert labels.iloc[0]["label"] == 0  # long timed out
    assert labels.iloc[0]["label_short"] == 1  # short hit TP at bar 2

    # Conservative tie-break for short when both high >= sl (2602) and low <= tp (2596)
    df_tie = df.copy()
    df_tie.loc[idx[1], "high"] = 2603.0
    df_tie.loc[idx[1], "low"] = 2594.0
    labels_tie = compute_triple_barrier_labels(df_tie, tp_mult=2.0, sl_mult=1.0, max_holding_bars=3, side=-1)
    assert labels_tie.iloc[0]["label"] == 0
    assert labels_tie.iloc[0]["label_short"] == 0
    assert labels_tie.iloc[0]["barrier_hit"] == "sl"
    assert labels_tie.iloc[0]["exit_bar_idx"] == 1
