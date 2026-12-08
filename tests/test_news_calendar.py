import json
from pathlib import Path

import pandas as pd

from xauusd_lab.config import RiskConfig
from xauusd_lab.news_calendar import build_blackout_mask, load_news_events


def test_blackout_mask_blocks_news_window_and_rollover(tmp_path: Path):
    cal = tmp_path / "cal.json"
    cal.write_text('{"events": [{"name": "NFP", "utc": "2026-10-02T12:30:00Z"}]}')
    events = load_news_events(cal)
    idx = pd.DatetimeIndex([
        "2026-10-02T11:45:00Z",  # allowed
        "2026-10-02T12:15:00Z",  # within -30m of NFP -> blocked
        "2026-10-02T12:45:00Z",  # within +30m of NFP -> blocked
        "2026-10-02T13:15:00Z",  # allowed
        "2026-10-02T21:15:00Z",  # rollover -> blocked
    ])
    mask = build_blackout_mask(
        idx, events, window_minutes=30, rollover_start_utc=21, rollover_end_utc=22
    )
    assert mask.tolist() == [False, True, True, False, True]


def test_blackout_mask_handles_boundaries_naive_index_and_empty_events(tmp_path: Path):
    cal = tmp_path / "empty.json"
    cal.write_text('{"events": []}')
    events = load_news_events(cal)
    assert len(events) == 0

    idx = pd.DatetimeIndex([
        "2026-10-02 20:59:00",  # before rollover
        "2026-10-02 21:00:00",  # rollover start (inclusive)
        "2026-10-02 21:59:00",  # inside rollover
        "2026-10-02 22:00:00",  # rollover end (exclusive)
    ])
    risk = RiskConfig()
    mask = build_blackout_mask(
        idx,
        events,
        window_minutes=risk.news_blackout_minutes,
        rollover_start_utc=risk.rollover_start_utc,
        rollover_end_utc=risk.rollover_end_utc,
    )
    assert mask.index.equals(idx)
    assert mask.dtype == bool
    assert mask.tolist() == [False, True, True, False]


def test_blackout_mask_exact_window_endpoints(tmp_path: Path):
    cal = tmp_path / "cal.json"
    cal.write_text('{"events": [{"name": "FOMC", "utc": "2026-06-17T18:00:00Z"}]}')
    events = load_news_events(cal)
    idx = pd.DatetimeIndex([
        "2026-06-17T17:29:59Z",  # outside -30m
        "2026-06-17T17:30:00Z",  # exact -30m -> blocked
        "2026-06-17T18:00:00Z",  # exact event -> blocked
        "2026-06-17T18:30:00Z",  # exact +30m -> blocked
        "2026-06-17T18:30:01Z",  # outside +30m
    ])
    mask = build_blackout_mask(idx, events, window_minutes=30, rollover_start_utc=21, rollover_end_utc=22)
    assert mask.tolist() == [False, True, True, True, False]


def test_curated_calendar_covers_2024_to_2026_cpi_nfp_fomc():
    cal_path = Path(__file__).resolve().parents[1] / "data" / "usd_high_impact_calendar.json"
    assert cal_path.exists()
    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    events_list = raw["events"]
    names = {e["name"] for e in events_list}
    assert {"CPI", "NFP", "FOMC"}.issubset(names)

    events = load_news_events(cal_path)
    assert str(events.tz) == "UTC"
    years = set(events.year.tolist())
    assert {2024, 2025, 2026}.issubset(years)
    # 2024-2026: 35 NFP (Oct 2025 omitted), 35 CPI (Oct 2025 omitted), 24 FOMC = 94 events
    assert len(events) == 94


def test_blackout_mask_supports_risk_config_empty_index_and_non_utc_tz(tmp_path: Path):
    cal = tmp_path / "cal.json"
    cal.write_text('{"events": [{"name": "CPI", "utc": "2026-08-12T12:30:00Z"}]}')
    events = load_news_events(cal)

    empty_idx = pd.DatetimeIndex([], tz="UTC")
    empty_mask = build_blackout_mask(empty_idx, events)
    assert len(empty_mask) == 0
    assert empty_mask.dtype == bool

    # 14:30+02:00 == 12:30Z (CPI); 23:15+02:00 == 21:15Z (rollover)
    finex_idx = pd.DatetimeIndex(
        ["2026-08-12T14:30:00+02:00", "2026-08-12T16:00:00+02:00", "2026-08-12T23:15:00+02:00"]
    )
    mask = build_blackout_mask(finex_idx, events, risk_config=RiskConfig())
    assert mask.index.equals(finex_idx)
    assert mask.tolist() == [True, False, True]


def test_blackout_mask_guards_nat_loads_default_calendar_and_custom_risk_config():
    default_events = load_news_events(None)
    assert len(default_events) > 0
    assert str(default_events.tz) == "UTC"

    events_with_nat = pd.DatetimeIndex(["2026-08-12T12:30:00Z", pd.NaT])
    idx_with_nat = pd.DatetimeIndex(["2026-08-12T12:35:00Z", pd.NaT, "2026-08-12T22:15:00Z"])
    custom_risk = RiskConfig(news_blackout_minutes=10, rollover_start_utc=22, rollover_end_utc=23)
    mask = build_blackout_mask(idx_with_nat, events_with_nat, risk_config=custom_risk)
    assert mask.tolist() == [True, False, True]
