from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from xauusd_lab.mt5_mcp import MT5MCPClient, load_mt5_mcp_env


def test_load_mt5_mcp_env_reads_dotenv_and_normalizes_loopback(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MT5_MCP_URL", raising=False)
    monkeypatch.delenv("MT5_MCP_TOKEN", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MT5_MCP_URL=http://127.0.0.1:22346/mcp\n"
        "MT5_MCP_TOKEN=secret_tok\n",
        encoding="utf-8",
    )
    url, token = load_mt5_mcp_env(env_file)
    assert url == "http://localhost:22346/mcp"
    assert token == "secret_tok"


def test_fetch_bars_converts_server_time_to_utc_and_deduplicates():
    client = MT5MCPClient("http://127.0.0.1:22346/mcp", "tok")
    assert client.url == "http://localhost:22346/mcp"

    client.call_tool = MagicMock(
        return_value={
            "symbol": "XAUUSD",
            "period": "M15",
            "ok": True,
            "history": [
                {
                    "time": "2026-12-08T10:15:00",
                    "open": 3783.97,
                    "high": 3787.22,
                    "low": 3782.01,
                    "close": 3786.72,
                    "tick_volume": 4908,
                    "spread": 18,
                },
                {
                    "time": "2026-12-08T10:00:00",
                    "open": 3777.96,
                    "high": 3785.06,
                    "low": 3777.38,
                    "close": 3784.02,
                    "tick_volume": 5886,
                    "spread": 18,
                },
                {
                    "time": "2026-12-08T10:00:00",
                    "open": 3777.96,
                    "high": 3785.06,
                    "low": 3777.38,
                    "close": 3784.02,
                    "tick_volume": 5886,
                    "spread": 18,
                },
            ],
        }
    )

    df = client.fetch_bars(
        symbol="XAUUSD",
        period="M15",
        datetime_from="2026-12-08T00:00:00Z",
        datetime_to="2026-12-08T12:00:00Z",
        server_utc_offset_hours=2,
    )
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert df.index.is_monotonic_increasing
    assert df.index[0] == pd.Timestamp("2026-12-08T08:00:00Z")
    assert df.iloc[0]["volume"] == 5886.0


def test_get_finex_profile_calibrates_spread_leverage_and_offset():
    client = MT5MCPClient("http://localhost:22346/mcp", "tok")

    def fake_call(name: str, arguments: dict | None = None) -> dict:
        if name == "get_marketwatch_symbols":
            return {
                "symbols": [
                    {
                        "symbol": "XAUUSD",
                        "contract_size": 100.0,
                        "volume_min": 0.01,
                        "volume_step": 0.01,
                        "bid": 3781.74,
                        "ask": 3781.92,
                        "trade_stops_level": 10,
                        "swap_long": -17.42,
                        "swap_short": 0.11,
                    }
                ]
            }
        if name == "get_trading_account_info":
            return {
                "account": {
                    "server": "FinexBisnisSolusi-Demo",
                    "balance": 13.48,
                    "equity": 13.48,
                    "margin_free": 13.48,
                }
            }
        if name == "get_time_information":
            return {
                "utc_time": "2026-12-08T08:14:09Z",
                "trade_server_last_known_time": "2026-12-08T10:14:09",
            }
        if name == "trade_order_calc_margin":
            return {"margin": 7.56}
        raise AssertionError(f"Unexpected tool call: {name}")

    client.call_tool = MagicMock(side_effect=fake_call)
    profile, info = client.get_finex_profile("XAUUSD")
    assert profile.symbol == "XAUUSD"
    assert profile.contract_size == 100.0
    assert profile.min_lot == 0.01
    assert profile.typical_spread_usd == pytest.approx(0.18, abs=1e-6)
    assert profile.max_leverage == 500
    assert profile.server_utc_offset_hours == 2
    assert info["balance"] == 13.48
    assert info["margin_001_lot"] == 7.56
