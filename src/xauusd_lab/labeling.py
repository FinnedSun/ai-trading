"""Causal Triple-Barrier labeling with conservative SL-first tie-breaking."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    atr_col: str = "atr_14",
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_holding_bars: int = 24,
) -> pd.DataFrame:
    """Compute triple-barrier labels for long entries at each bar's close.

    For each bar ``i``, scans strictly future bars ``j in [i + 1, min(i + max_holding_bars, N - 1)]``:
    - Upper barrier (TP): ``close[i] + tp_mult * atr[i]``
    - Lower barrier (SL): ``close[i] - sl_mult * atr[i]``
    - Conservative tie-break: if both ``high[j] >= tp`` and ``low[j] <= sl`` on the same bar ``j``,
      SL is assumed to be hit first (``label = 0``, ``barrier_hit = "sl"``).
    - If neither barrier is touched within ``max_holding_bars`` (or at the end of the series),
      ``label = 0`` and ``barrier_hit = "timeout"``.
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
                "exit_bar_idx": pd.Series(dtype=int),
                "barrier_hit": pd.Series(dtype=object),
            },
            index=df.index,
        )

    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atrs = df[atr_col].to_numpy(dtype=float)

    labels = np.zeros(n, dtype=int)
    exit_indices = np.arange(n, dtype=int)
    barrier_hits = np.full(n, "timeout", dtype=object)

    for i in range(n):
        atr = atrs[i]
        entry = closes[i]
        if not np.isfinite(atr) or atr <= 0.0 or not np.isfinite(entry):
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

        tp_level = entry + tp_mult * atr
        sl_level = entry - sl_mult * atr

        hit_found = False
        for j in range(i + 1, end_idx + 1):
            sl_touched = lows[j] <= sl_level
            tp_touched = highs[j] >= tp_level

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

    return pd.DataFrame(
        {
            "label": labels,
            "exit_bar_idx": exit_indices,
            "barrier_hit": barrier_hits,
        },
        index=df.index,
    )
