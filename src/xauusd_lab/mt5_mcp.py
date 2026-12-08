from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from xauusd_lab.config import FinexBrokerProfile

DEFAULT_MT5_MCP_URL = "http://localhost:22346/mcp"
_OHLCV_COLS = ["open", "high", "low", "close", "volume"]


def _normalize_loopback_url(url: str) -> str:
    """Replace 127.0.0.1 with localhost because MT5 MCP rejects direct IP access."""
    return url.replace("://127.0.0.1", "://localhost")


def load_mt5_mcp_env(env_path: Path | str = Path(".env")) -> tuple[str, str]:
    """Load MT5_MCP_URL and MT5_MCP_TOKEN from environment variables or a .env file."""
    env_vals: dict[str, str] = {}
    path = Path(env_path)
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env_vals[key.strip()] = value.strip().strip('"').strip("'")

    url = os.environ.get("MT5_MCP_URL") or env_vals.get("MT5_MCP_URL") or DEFAULT_MT5_MCP_URL
    token = os.environ.get("MT5_MCP_TOKEN") or env_vals.get("MT5_MCP_TOKEN") or ""
    if not token:
        raise ValueError("MT5_MCP_TOKEN is not set in environment or .env")
    return _normalize_loopback_url(url), token


def _extract_json_payload(raw_body: str) -> dict[str, Any]:
    text = raw_body.strip()
    if not text:
        return {}
    for line in text.splitlines():
        if line.startswith("data: "):
            text = line[6:].strip()
            break
    return json.loads(text)


class MT5MCPClient:
    """Minimal Streamable HTTP MCP client for MetaTrader 5's built-in Terminal MCP server."""

    def __init__(self, url: str, token: str, timeout: float = 30.0) -> None:
        self.url = _normalize_loopback_url(url)
        self.token = token
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._session_id: str | None = None
        self._initialized = False
        self._req_id = 0

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.token}",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self._session_id = sid
            body = resp.read().decode("utf-8", errors="replace")
        return _extract_json_payload(body)

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._req_id += 1
        self._post(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "xauusd-lab", "version": "0.1.0"},
                },
            }
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True
        # MT5 MCP requires get_workspace_info as the first tool call of every session.
        self.call_tool("get_workspace_info", {})

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.ensure_initialized()
        self._req_id += 1
        resp = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
        if "error" in resp:
            raise RuntimeError(f"MT5 MCP tool '{name}' failed: {resp['error']}")
        result = resp.get("result", {})
        if result.get("isError"):
            raise RuntimeError(f"MT5 MCP tool '{name}' returned error: {result}")
        content = result.get("content", [])
        if not content:
            return {}
        text = content[0].get("text", "{}")
        return json.loads(text)

    def fetch_bars(
        self,
        symbol: str,
        period: str,
        datetime_from: str,
        datetime_to: str,
        limit: int = 100000,
        server_utc_offset_hours: int = 2,
    ) -> pd.DataFrame:
        payload = self.call_tool(
            "get_chart_history",
            {
                "symbol": symbol,
                "period": period,
                "datetime_from": datetime_from,
                "datetime_to": datetime_to,
                "limit": limit,
            },
        )
        history = payload.get("history", [])
        if not history:
            raise ValueError(f"MT5 MCP returned no bars for {symbol} {period}")

        df = pd.DataFrame(history)
        ts = pd.to_datetime(df["time"], utc=False)
        if ts.dt.tz is None:
            ts = (ts - timedelta(hours=server_utc_offset_hours)).dt.tz_localize("UTC")
        else:
            ts = ts.dt.tz_convert("UTC")

        vol_col = "real_volume" if "real_volume" in df.columns and df["real_volume"].gt(0).any() else "tick_volume"
        out = pd.DataFrame(
            {
                "open": df["open"].astype(float).to_numpy(),
                "high": df["high"].astype(float).to_numpy(),
                "low": df["low"].astype(float).to_numpy(),
                "close": df["close"].astype(float).to_numpy(),
                "volume": df[vol_col].astype(float).to_numpy(),
            },
            index=pd.DatetimeIndex(ts, name="timestamp"),
        )
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]
        return out[_OHLCV_COLS]

    def get_finex_profile(self, symbol: str = "XAUUSD") -> tuple[FinexBrokerProfile, dict[str, Any]]:
        sym_resp = self.call_tool("get_marketwatch_symbols", {"symbol": symbol})
        symbols = sym_resp.get("symbols", [])
        if not symbols:
            raise ValueError(f"Symbol '{symbol}' not found in MT5 Market Watch")
        sym = symbols[0]

        acc_resp = self.call_tool("get_trading_account_info", {})
        acc = acc_resp.get("account", {})

        time_resp = self.call_tool("get_time_information", {})
        utc_now = pd.Timestamp(time_resp["utc_time"])
        if utc_now.tzinfo is None:
            utc_now = utc_now.tz_localize("UTC")
        srv_now = pd.Timestamp(time_resp["trade_server_last_known_time"])
        offset_hours = int(round((srv_now.tz_localize(None) - utc_now.tz_convert("UTC").tz_localize(None)).total_seconds() / 3600.0))

        ask = float(sym["ask"])
        bid = float(sym["bid"])
        spread = round(max(0.0, ask - bid), 4)
        contract_size = float(sym.get("contract_size", 100.0))
        min_lot = float(sym.get("volume_min", 0.01))
        lot_step = float(sym.get("volume_step", 0.01))

        margin_resp = self.call_tool(
            "trade_order_calc_margin",
            {"symbol": symbol, "type": "buy", "volume": min_lot, "price": ask},
        )
        margin_val = float(margin_resp["margin"])
        inferred_leverage = int(round((min_lot * contract_size * ask) / margin_val)) if margin_val > 0 else 500

        profile = FinexBrokerProfile(
            symbol=str(sym["symbol"]),
            contract_size=contract_size,
            min_lot=min_lot,
            lot_step=lot_step,
            max_leverage=inferred_leverage,
            typical_spread_usd=spread if spread > 0 else 0.35,
            server_utc_offset_hours=offset_hours,
        )
        info = {
            "server": acc.get("server", ""),
            "account_type": str(acc.get("type", "")).lower(),
            "balance": float(acc.get("balance", 0.0)),
            "equity": float(acc.get("equity", 0.0)),
            "margin_free": float(acc.get("margin_free", 0.0)),
            "bid": bid,
            "ask": ask,
            "digits": int(sym.get("digits", 2)),
            "point": float(sym.get("point", 0.01)),
            "spread_usd": spread,
            "margin_001_lot": margin_val,
            "trade_stops_level": int(sym.get("trade_stops_level", 0)),
            "swap_long": float(sym.get("swap_long", 0.0)),
            "swap_short": float(sym.get("swap_short", 0.0)),
        }
        return profile, info

    def get_open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        args: dict[str, Any] = {"include_orders": False}
        if symbol is not None:
            args["symbol"] = symbol
        resp = self.call_tool("get_trading_open_positions", args)
        return list(resp.get("positions", []))

    def check_market_order(
        self,
        symbol: str,
        side: str,
        volume: float,
        sl: float | None = None,
        tp: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"symbol": symbol, "type": side.lower(), "volume": float(volume)}
        if sl is not None:
            args["sl"] = float(sl)
        if tp is not None:
            args["tp"] = float(tp)
        return self.call_tool("trade_check_market_order", args)

    def send_market_order(
        self,
        symbol: str,
        side: str,
        volume: float,
        sl: float | None = None,
        tp: float | None = None,
        comment: str = "xauusd_lab_h1",
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "symbol": symbol,
            "type": side.lower(),
            "volume": float(volume),
            "comment": comment[:31],
        }
        if sl is not None:
            args["sl"] = float(sl)
        if tp is not None:
            args["tp"] = float(tp)
        return self.call_tool("trade_send_market_order", args)

    def close_position(self, symbol: str, position_ticket: str) -> dict[str, Any]:
        return self.call_tool(
            "trade_close_single_position",
            {"symbol": symbol, "position_ticket": str(position_ticket)},
        )

    def get_history_positions(self, symbol: str | None = None, days: int = 30) -> list[dict[str, Any]]:
        end_utc = datetime.now(timezone.utc) + timedelta(days=1)
        start_utc = end_utc - timedelta(days=days + 1)
        args: dict[str, Any] = {
            "datetime_from": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "datetime_to": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if symbol is not None:
            args["symbol"] = symbol
        resp = self.call_tool("get_trading_history_positions", args)
        return list(resp.get("positions", []))
