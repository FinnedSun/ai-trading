"""Broker, risk, and validation configuration dataclasses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FinexBrokerProfile:
    """Finex XAU/USD trading and execution assumptions."""

    symbol: str = "XAUUSD"
    contract_size: float = 100.0
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_leverage: int = 500
    typical_spread_usd: float = 0.35
    rollover_spread_usd: float = 1.20
    commission_per_lot_usd: float = 0.0
    slippage_usd: float = 0.10
    stop_out_margin_pct: float = 20.0
    server_utc_offset_hours: int = 2


@dataclass(frozen=True)
class RiskConfig:
    """Account risk guardrails and trading session filters."""

    daily_profit_cap_pct: float = 0.15
    daily_loss_limit_pct: float = -0.05
    risk_per_trade_pct: float = 0.01
    max_open_positions: int = 1
    max_spread_usd: float = 0.80
    session_start_utc: int = 7
    session_end_utc: int = 20
    rollover_start_utc: int = 21
    rollover_end_utc: int = 22
    news_blackout_minutes: int = 30


@dataclass(frozen=True)
class GoNoGoCriteria:
    """Out-of-sample validation thresholds for strategy promotion."""

    min_oos_profit_factor: float = 1.25
    min_positive_fold_ratio: float = 0.60
    max_benchmark_drawdown_pct: float = 0.15
    min_oos_trades: int = 50


def load_broker_profile(path: Path | None = None) -> FinexBrokerProfile:
    """Load a Finex broker profile with optional JSON overrides."""
    if path is None:
        return FinexBrokerProfile()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in broker profile config: {path}")
    return FinexBrokerProfile(**raw)
