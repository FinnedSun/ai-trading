"""Causal Triple-Barrier labeling with conservative SL-first tie-breaking."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _scan_barriers(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    atrs: np.ndarray,
    sides: np.ndarray,
    tp_mult: float,
    sl_mult: float,
    max_holding_bars: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scan strictly future bars for directional TP/SL hits with SL-first tie-breaking."""
    n = len(closes)
    labels = np.zeros(n, dtype=int)
    exit_indices = np.arange(n, dtype=int)
    barrier_hits = np.full(n, "timeout", dtype=object)

    for i in range(n):
        atr = atrs[i]
        entry = closes[i]
        side = int(sides[i])
        if side not in (1, -1) or not np.isfinite(atr) or atr <= 0.0 or not np.isfinite(entry):
            exit_indices[i] = i
            barrier_hits[i] = "timeout"
            labels[i] = 0
            continue

        end_idx = min(i + max_holding_bars, n - 1)
        if end_idx <= i:
            exit_indices[i] = i
            barrier_hits[i] = "timeout"
            labels[i] = 0
            continue

        tp_level = entry + side * tp_mult * atr
        sl_level = entry - side * sl_mult * atr

        hit_found = False
        for j in range(i + 1, end_idx + 1):
            if side == 1:
                sl_touched = lows[j] <= sl_level
                tp_touched = highs[j] >= tp_level
            else:
                sl_touched = highs[j] >= sl_level
                tp_touched = lows[j] <= tp_level

            # Conservative tie-breaking: SL takes precedence if both touch on the same bar.
            if sl_touched:
                labels[i] = 0
                exit_indices[i] = j
                barrier_hits[i] = "sl"
                hit_found = True
                break
            if tp_touched:
                labels[i] = 1
                exit_indices[i] = j
                barrier_hits[i] = "tp"
                hit_found = True
                break

        if not hit_found:
            labels[i] = 0
            exit_indices[i] = end_idx
            barrier_hits[i] = "timeout"

    return labels, exit_indices, barrier_hits


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    atr_col: str = "atr_14",
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_holding_bars: int = 24,
    side: int | pd.Series = 1,
) -> pd.DataFrame:
    """Compute causal triple-barrier labels for long and short entries at each bar's close.

    For each bar ``i``, scans strictly future bars ``j in [i + 1, min(i + max_holding_bars, N - 1)]``:
    - Long (``side=1``): TP is ``close[i] + tp_mult * atr[i]``, SL is ``close[i] - sl_mult * atr[i]``.
    - Short (``side=-1``): TP is ``close[i] - tp_mult * atr[i]``, SL is ``close[i] + sl_mult * atr[i]``.
    - Conservative tie-break: if both TP and SL touch on the same bar ``j``, SL wins (``label = 0``).
    - Always includes ``label_short`` (short-entry outcomes) alongside ``label`` so meta-labeling
      can align targets with both ``+1`` and ``-1`` primary signals.
    """
    required = {"high", "low", "close", atr_col}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for triple-barrier labeling: {missing}")

    if max_holding_bars < 1:
        raise ValueError("max_holding_bars must be >= 1")

    n = len(df)
    if n == 0:
        return pd.DataFrame(
            {
                "label": pd.Series(dtype=int),
                "label_short": pd.Series(dtype=int),
                "exit_bar_idx": pd.Series(dtype=int),
                "barrier_hit": pd.Series(dtype=object),
            },
            index=df.index,
        )

    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atrs = df[atr_col].to_numpy(dtype=float)

    if isinstance(side, pd.Series):
        sides_primary = side.reindex(df.index).fillna(0).to_numpy(dtype=int)
    else:
        sides_primary = np.full(n, int(side), dtype=int)

    labels, exit_indices, barrier_hits = _scan_barriers(
        closes, highs, lows, atrs, sides_primary, tp_mult, sl_mult, max_holding_bars
    )
    labels_short, _, _ = _scan_barriers(
        closes, highs, lows, atrs, np.full(n, -1, dtype=int), tp_mult, sl_mult, max_holding_bars
    )

    return pd.DataFrame(
        {
            "label": labels,
            "label_short": labels_short,
            "exit_bar_idx": exit_indices,
            "barrier_hit": barrier_hits,
        },
        index=df.index,
    )
