"""Zero-cost local USD high-impact news and rollover blackout calendar."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from xauusd_lab.config import RiskConfig

DEFAULT_CALENDAR_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "usd_high_impact_calendar.json"
)


def _to_utc_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Normalize a DatetimeIndex to UTC without mutating the caller's index."""
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(index)
    if index.tz is None:
        return index.tz_localize("UTC")
    return index.tz_convert("UTC")


def load_news_events(path: Path | None = None) -> pd.DatetimeIndex:
    """Load UTC timestamps of high-impact USD news events from a local JSON calendar."""
    calendar_path = DEFAULT_CALENDAR_PATH if path is None else Path(path)
    raw = json.loads(calendar_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("events"), list):
        raise ValueError(f"Expected JSON object with an 'events' list: {calendar_path}")

    timestamps = [entry["utc"] for entry in raw["events"]]
    if not timestamps:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).sort_values()


def build_blackout_mask(
    index: pd.DatetimeIndex,
    events: pd.DatetimeIndex,
    window_minutes: int = 30,
    rollover_start_utc: int = 21,
    rollover_end_utc: int = 22,
    risk_config: RiskConfig | None = None,
) -> pd.Series:
    """Build a boolean Series indicating bars blocked by USD news windows or rollover."""
    if risk_config is not None:
        window_minutes = risk_config.news_blackout_minutes
        rollover_start_utc = risk_config.rollover_start_utc
        rollover_end_utc = risk_config.rollover_end_utc

    if window_minutes < 0:
        raise ValueError(f"window_minutes must be non-negative, got {window_minutes}")
    if not (0 <= rollover_start_utc <= 23):
        raise ValueError(f"rollover_start_utc must be in 0..23, got {rollover_start_utc}")
    if not (0 <= rollover_end_utc <= 24):
        raise ValueError(f"rollover_end_utc must be in 0..24, got {rollover_end_utc}")

    if len(index) == 0:
        return pd.Series([], index=index, dtype=bool)

    utc_index = _to_utc_index(index)
    hours = utc_index.hour

    if rollover_start_utc == rollover_end_utc:
        rollover_blocked = np.zeros(len(utc_index), dtype=bool)
    elif rollover_start_utc < rollover_end_utc:
        rollover_blocked = (hours >= rollover_start_utc) & (hours < rollover_end_utc)
    else:
        rollover_blocked = (hours >= rollover_start_utc) | (hours < rollover_end_utc)

    news_blocked = np.zeros(len(utc_index), dtype=bool)
    valid_events = _to_utc_index(events)
    valid_events = valid_events[~valid_events.isna()].sort_values()
    valid_bar_mask = ~utc_index.isna()
    if len(valid_events) > 0 and np.any(valid_bar_mask):
        bar_ns = utc_index[valid_bar_mask].as_unit("ns").asi8
        event_ns = valid_events.as_unit("ns").asi8
        window_ns = int(pd.Timedelta(minutes=window_minutes).as_unit("ns").value)

        pos = np.searchsorted(event_ns, bar_ns)
        min_dist = np.full(len(bar_ns), np.iinfo(np.int64).max, dtype=np.int64)

        has_right = pos < len(event_ns)
        if np.any(has_right):
            min_dist[has_right] = np.minimum(
                min_dist[has_right], event_ns[pos[has_right]] - bar_ns[has_right]
            )

        has_left = pos > 0
        if np.any(has_left):
            min_dist[has_left] = np.minimum(
                min_dist[has_left], bar_ns[has_left] - event_ns[pos[has_left] - 1]
            )

        news_blocked[valid_bar_mask] = min_dist <= window_ns

    return pd.Series(rollover_blocked | news_blocked, index=index, dtype=bool)
