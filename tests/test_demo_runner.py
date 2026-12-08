"""Tests for Phase 2 autonomous MT5 MCP demo runner."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from xauusd_lab.config import FinexBrokerProfile, RiskConfig
from xauusd_lab.demo_runner import DemoBotConfig, run_demo_cycle


class _DummyModel:
    def __init__(self, signal: int) -> None:
        self.signal = signal

    def predict_signals(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.signal, index=X.index, dtype=int)


def _make_ohlcv(periods: int = 120, freq: str = "1h", end_utc: str = "2026-10-01 12:00") -> pd.DataFrame:
    idx = pd.date_range(end=end_utc, periods=periods, freq=freq, tz="UTC")
    close = np.full(periods, 3780.0)
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "volume": 100.0,
        },
        index=idx,
    )


def _make_mock_client(
    account_type: str = "demo",
    balance: float = 1000.0,
    equity: float = 1000.0,
    margin_free: float = 1000.0,
    spread_usd: float = 0.18,
    utc_time: str = "2026-10-01T12:05:00Z",
    server_time: str = "2026-10-01T14:05:00",
    open_positions: list[dict] | None = None,
) -> MagicMock:
    client = MagicMock()
    profile = FinexBrokerProfile(typical_spread_usd=spread_usd, max_leverage=500, server_utc_offset_hours=2)
    info = {
        "server": "FinexBisnisSolusi-Demo",
        "account_type": account_type,
        "balance": balance,
        "equity": equity,
        "margin_free": margin_free,
        "bid": 3780.0,
        "ask": round(3780.0 + spread_usd, 2),
        "digits": 2,
        "point": 0.01,
        "spread_usd": spread_usd,
        "margin_001_lot": 7.56,
        "trade_stops_level": 10,
    }
    client.get_finex_profile.return_value = (profile, info)
    client.call_tool.return_value = {
        "utc_time": utc_time,
        "trade_server_last_known_time": server_time,
    }
    client.get_open_positions.return_value = open_positions or []
    client.fetch_bars.side_effect = [
        _make_ohlcv(120, "1h", "2026-10-01 12:00"),  # includes forming 12:00 bar
        _make_ohlcv(80, "4h", "2026-10-01 12:00"),
        _make_ohlcv(60, "1D", "2026-10-01 00:00"),
    ]
    client.check_market_order.return_value = {"retcode": 0, "margin_free": margin_free - 7.56}
    client.send_market_order.return_value = {"retcode": 10009, "order": 123456}
    client.close_position.return_value = {"retcode": 10009}
    return client


def test_demo_lock_rejects_non_demo_account(tmp_path: Path):
    client = _make_mock_client(account_type="real")
    with pytest.raises(RuntimeError, match="Demo"):
        run_demo_cycle(
            client=client,
            model=_DummyModel(1),
            cfg=DemoBotConfig(),
            risk=RiskConfig(risk_per_trade_pct=0.005),
            state_path=tmp_path / "state.json",
            log_path=tmp_path / "log.jsonl",
            execute=False,
        )


def test_daily_profit_cap_halts_and_resets_next_server_day(tmp_path: Path):
    state_path = tmp_path / "state.json"
    state_path.write_text(
        json.dumps(
            {
                "server_date": "2026-10-01",
                "day_start_balance": 100.0,
                "halted_by_cap": False,
                "halted_by_loss": False,
                "last_processed_bar_utc": None,
            }
        ),
        encoding="utf-8",
    )
    client = _make_mock_client(balance=116.0, equity=116.0)
    res = run_demo_cycle(
        client=client,
        model=_DummyModel(1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=state_path,
        log_path=tmp_path / "log.jsonl",
        execute=True,
    )
    assert res["action"] == "HALT_DAILY_PROFIT_CAP"
    client.send_market_order.assert_not_called()

    # Next non-news server day resets cap and allows evaluation
    client2 = _make_mock_client(
        balance=116.0,
        equity=116.0,
        utc_time="2026-10-05T12:05:00Z",
        server_time="2026-10-05T14:05:00",
    )
    client2.fetch_bars.side_effect = [
        _make_ohlcv(120, "1h", "2026-10-05 12:00"),
        _make_ohlcv(80, "4h", "2026-10-05 12:00"),
        _make_ohlcv(60, "1D", "2026-10-05 00:00"),
    ]
    res2 = run_demo_cycle(
        client=client2,
        model=_DummyModel(1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=state_path,
        log_path=tmp_path / "log.jsonl",
        execute=False,
    )
    assert res2["action"] == "DRY_RUN_SIGNAL"


def test_daily_loss_limit_closes_open_position_when_execute_true(tmp_path: Path):
    state_path = tmp_path / "state.json"
    state_path.write_text(
        json.dumps(
            {
                "server_date": "2026-10-01",
                "day_start_balance": 100.0,
                "halted_by_cap": False,
                "halted_by_loss": False,
                "last_processed_bar_utc": None,
            }
        ),
        encoding="utf-8",
    )
    client = _make_mock_client(
        balance=100.0,
        equity=94.5,
        open_positions=[{"ticket": 998877, "symbol": "XAUUSD", "time": "2026-10-01T10:00:00"}],
    )
    res = run_demo_cycle(
        client=client,
        model=_DummyModel(1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=state_path,
        log_path=tmp_path / "log.jsonl",
        execute=True,
    )
    assert res["action"] == "HALT_DAILY_LOSS"
    client.close_position.assert_called_once_with("XAUUSD", "998877")


def test_forming_bar_dropped_idempotency_and_execute_flow(tmp_path: Path):
    state_path = tmp_path / "state.json"
    log_path = tmp_path / "log.jsonl"
    client = _make_mock_client(balance=1000.0, equity=1000.0, margin_free=1000.0)

    res_dry = run_demo_cycle(
        client=client,
        model=_DummyModel(1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=state_path,
        log_path=log_path,
        execute=False,
    )
    assert res_dry["action"] == "DRY_RUN_SIGNAL"
    assert res_dry["closed_bar_utc"] == "2026-10-01T11:00:00+00:00"
    assert res_dry["sl"] < 3780.0 < res_dry["tp"]
    client.check_market_order.assert_called_once()
    client.send_market_order.assert_not_called()

    # Running again on the same closed hour skips duplicate execution
    client2 = _make_mock_client(balance=1000.0, equity=1000.0, margin_free=1000.0)
    res_dup = run_demo_cycle(
        client=client2,
        model=_DummyModel(1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=state_path,
        log_path=log_path,
        execute=True,
    )
    assert res_dup["action"] == "SKIP_ALREADY_PROCESSED"
    client2.send_market_order.assert_not_called()

    # Next hour with execute=True sends order
    client3 = _make_mock_client(
        balance=1000.0,
        equity=1000.0,
        margin_free=1000.0,
        utc_time="2026-10-01T13:05:00Z",
        server_time="2026-10-01T15:05:00",
    )
    client3.fetch_bars.side_effect = [
        _make_ohlcv(120, "1h", "2026-10-01 13:00"),
        _make_ohlcv(80, "4h", "2026-10-01 12:00"),
        _make_ohlcv(60, "1D", "2026-10-01 00:00"),
    ]
    res_exec = run_demo_cycle(
        client=client3,
        model=_DummyModel(-1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=state_path,
        log_path=log_path,
        execute=True,
    )
    assert res_exec["action"] == "ORDER_SENT"
    assert res_exec["side"] == "sell"
    client3.send_market_order.assert_called_once()


def test_timeout_closes_position_using_real_mt5_field_names(tmp_path: Path):
    # Real Finex MCP records use position_id / create_time (server time, UTC+2).
    client = _make_mock_client(
        open_positions=[
            {"position_id": "565034608", "symbol": "XAUUSD", "create_time": "2026-09-29T10:00:00"},
        ],
    )
    res = run_demo_cycle(
        client=client,
        model=_DummyModel(1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=tmp_path / "state.json",
        log_path=tmp_path / "log.jsonl",
        execute=True,
    )
    assert res["action"] == "CLOSE_TIMEOUT"
    client.close_position.assert_called_once_with("XAUUSD", "565034608")


def test_m1_timeframe_drops_forming_minute_bar_and_fetches_m1_m5_m15(tmp_path: Path):
    client = _make_mock_client(
        balance=1000.0,
        equity=1000.0,
        margin_free=1000.0,
        utc_time="2026-10-01T12:05:10Z",
        server_time="2026-10-01T14:05:10",
    )
    client.fetch_bars.side_effect = [
        _make_ohlcv(120, "1min", "2026-10-01 12:05"),
        _make_ohlcv(80, "5min", "2026-10-01 12:05"),
        _make_ohlcv(60, "15min", "2026-10-01 12:00"),
    ]
    res = run_demo_cycle(
        client=client,
        model=_DummyModel(1),
        cfg=DemoBotConfig(timeframe="M1", max_holding_bars=30),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=tmp_path / "state.json",
        log_path=tmp_path / "log.jsonl",
        execute=False,
    )
    assert res["action"] == "DRY_RUN_SIGNAL"
    assert res["closed_bar_utc"] == "2026-10-01T12:04:00+00:00"
    periods_called = [call.args[1] for call in client.fetch_bars.call_args_list]
    assert periods_called == ["M1", "M5", "M15"]


def test_dry_run_handles_mcp_trading_disabled_gracefully(tmp_path: Path):
    client = _make_mock_client(balance=1000.0, equity=1000.0, margin_free=1000.0)
    client.check_market_order.side_effect = RuntimeError("Tool 'trade_check_market_order' trading is not permitted")
    res = run_demo_cycle(
        client=client,
        model=_DummyModel(1),
        cfg=DemoBotConfig(),
        risk=RiskConfig(risk_per_trade_pct=0.005),
        state_path=tmp_path / "state.json",
        log_path=tmp_path / "log.jsonl",
        execute=False,
    )
    assert res["action"] == "DRY_RUN_SIGNAL"
    assert "warning" in res["check_result"]
