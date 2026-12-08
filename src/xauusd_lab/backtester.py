"""Realistic Finex XAU/USD backtester with deterministic risk gates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from xauusd_lab.config import FinexBrokerProfile, RiskConfig


@dataclass(frozen=True)
class TradeRecord:
    """Completed trade execution and outcome record."""

    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: int
    lots: float
    entry_price: float
    exit_price: float
    pnl_usd: float
    exit_reason: str
    min_lot_override: bool


@dataclass(frozen=True)
class BacktestResult:
    """Full backtest simulation output."""

    initial_balance: float
    final_equity: float
    equity_curve: pd.Series
    trades: list[TradeRecord]
    stopped_out: bool
    min_lot_override_count: int
    blocked_by_cap_count: int
    blocked_by_loss_count: int


@dataclass
class _OpenPosition:
    entry_time: pd.Timestamp
    side: int
    lots: float
    entry_price: float
    tp_price: float
    sl_price: float
    used_margin: float
    commission_usd: float
    min_lot_override: bool
    bars_held: int = 0


def _ensure_utc_index(index: pd.Index) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("df.index must be a pandas DatetimeIndex")
    if index.tz is None:
        return index.tz_localize("UTC")
    return index.tz_convert("UTC")


def _bar_spread_usd(ts_utc: pd.Timestamp, broker: FinexBrokerProfile, risk: RiskConfig) -> float:
    in_rollover = risk.rollover_start_utc <= ts_utc.hour < risk.rollover_end_utc
    return broker.rollover_spread_usd if in_rollover else broker.typical_spread_usd


def _compute_position_size(
    balance: float,
    entry_price: float,
    atr_val: float,
    sl_atr_mult: float,
    broker: FinexBrokerProfile,
    risk: RiskConfig,
) -> tuple[float, float, bool] | None:
    """Return ``(lots, used_margin, min_lot_override)`` or ``None`` if unopenable."""
    sl_dist = sl_atr_mult * atr_val
    if not np.isfinite(atr_val) or atr_val <= 0.0 or not np.isfinite(sl_dist) or sl_dist <= 0.0:
        return None
    if not np.isfinite(entry_price) or entry_price <= 0.0 or balance <= 0.0:
        return None

    margin_per_lot = broker.contract_size * entry_price / broker.max_leverage
    if margin_per_lot <= 0.0:
        return None

    risk_usd = balance * risk.risk_per_trade_pct
    raw_lots = risk_usd / (sl_dist * broker.contract_size)
    steps = math.floor(raw_lots / broker.lot_step + 1e-12)
    lots = round(steps * broker.lot_step, 8)
    min_lot_override = False

    if lots < broker.min_lot:
        min_margin = broker.min_lot * margin_per_lot
        if balance < min_margin:
            return None
        lots = broker.min_lot
        min_lot_override = True

    used_margin = lots * margin_per_lot
    if balance < used_margin:
        max_steps = math.floor((balance / margin_per_lot) / broker.lot_step + 1e-12)
        lots = round(max_steps * broker.lot_step, 8)
        if lots < broker.min_lot:
            return None
        used_margin = lots * margin_per_lot

    return lots, used_margin, min_lot_override


def _calc_pnl(
    side: int,
    entry_price: float,
    exit_price: float,
    lots: float,
    contract_size: float,
    commission_usd: float,
) -> float:
    return side * (exit_price - entry_price) * lots * contract_size - commission_usd


def simulate_strategy(
    df: pd.DataFrame,
    signals: pd.Series,
    atr: pd.Series,
    blackout_mask: pd.Series,
    initial_balance: float,
    broker: FinexBrokerProfile,
    risk: RiskConfig,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.0,
    max_holding_bars: int = 24,
) -> BacktestResult:
    """Simulate bar-by-bar XAU/USD execution under Finex constraints and risk gates."""
    required = {"open", "high", "low", "close"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required OHLC columns: {missing}")
    if initial_balance <= 0.0:
        raise ValueError("initial_balance must be > 0")
    if max_holding_bars < 1:
        raise ValueError("max_holding_bars must be >= 1")
    if tp_atr_mult <= 0.0:
        raise ValueError("tp_atr_mult must be > 0")
    if sl_atr_mult <= 0.0:
        raise ValueError("sl_atr_mult must be > 0")

    if len(df) == 0:
        return BacktestResult(
            initial_balance=float(initial_balance),
            final_equity=float(initial_balance),
            equity_curve=pd.Series(dtype=float, index=df.index),
            trades=[],
            stopped_out=False,
            min_lot_override_count=0,
            blocked_by_cap_count=0,
            blocked_by_loss_count=0,
        )

    utc_index = _ensure_utc_index(df.index)
    sig_vals = signals.reindex(df.index).fillna(0).to_numpy(dtype=int)
    atr_vals = atr.reindex(df.index).to_numpy(dtype=float)
    blk_vals = blackout_mask.reindex(df.index).fillna(False).to_numpy(dtype=bool)

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)

    balance = float(initial_balance)
    equity_values = np.empty(len(df), dtype=float)
    trades: list[TradeRecord] = []

    position: _OpenPosition | None = None
    stopped_out = False
    min_lot_override_count = 0
    blocked_by_cap_count = 0
    blocked_by_loss_count = 0

    current_server_date: date | None = None
    day_start_balance = balance
    halted_by_loss_today = False
    capped_by_profit_today = False

    pending_signal = 0
    pending_atr = np.nan

    server_offset = timedelta(hours=broker.server_utc_offset_hours)

    for i in range(len(df)):
        ts_utc = utc_index[i]
        server_date = (ts_utc + server_offset).date()

        if current_server_date != server_date:
            current_server_date = server_date
            if position is None:
                day_start_balance = balance
            else:
                floating = _calc_pnl(
                    position.side,
                    position.entry_price,
                    opens[i],
                    position.lots,
                    broker.contract_size,
                    position.commission_usd,
                )
                day_start_balance = max(0.0, balance + floating)
            halted_by_loss_today = False
            capped_by_profit_today = False

        # Step 1: Execute pending signal from bar i - 1 at bar i open (anti-lookahead).
        if position is None and not stopped_out and pending_signal in (1, -1) and risk.max_open_positions >= 1:
            spread = _bar_spread_usd(ts_utc, broker, risk)
            in_session = risk.session_start_utc <= ts_utc.hour < risk.session_end_utc
            if in_session and not blk_vals[i] and spread <= risk.max_spread_usd:
                half_spread = spread / 2.0
                entry_price = opens[i] + pending_signal * (half_spread + broker.slippage_usd)
                sizing = _compute_position_size(
                    balance=balance,
                    entry_price=entry_price,
                    atr_val=pending_atr,
                    sl_atr_mult=sl_atr_mult,
                    broker=broker,
                    risk=risk,
                )
                if sizing is not None:
                    lots, used_margin, min_lot_override = sizing
                    if min_lot_override:
                        min_lot_override_count += 1
                    tp_price = entry_price + pending_signal * tp_atr_mult * pending_atr
                    sl_price = entry_price - pending_signal * sl_atr_mult * pending_atr
                    position = _OpenPosition(
                        entry_time=df.index[i],
                        side=pending_signal,
                        lots=lots,
                        entry_price=entry_price,
                        tp_price=tp_price,
                        sl_price=sl_price,
                        used_margin=used_margin,
                        commission_usd=broker.commission_per_lot_usd * lots,
                        min_lot_override=min_lot_override,
                    )
        pending_signal = 0
        pending_atr = np.nan

        # Step 2: Manage active position on bar i.
        half_spread = _bar_spread_usd(ts_utc, broker, risk) / 2.0
        if position is not None:
            position.bars_held += 1
            worst_price = lows[i] if position.side == 1 else highs[i]
            worst_exit_price = worst_price - position.side * (half_spread + broker.slippage_usd)
            worst_pnl = _calc_pnl(
                position.side,
                position.entry_price,
                worst_exit_price,
                position.lots,
                broker.contract_size,
                position.commission_usd,
            )
            worst_equity = balance + worst_pnl
            margin_level_pct = (worst_equity / position.used_margin) * 100.0 if position.used_margin > 0 else 0.0

            exit_price: float | None = None
            exit_reason: str | None = None
            realized_pnl: float | None = None

            if margin_level_pct <= broker.stop_out_margin_pct:
                exit_price = worst_exit_price
                exit_reason = "stop_out"
                new_balance = max(0.0, worst_equity)
                realized_pnl = new_balance - balance
                balance = new_balance
                stopped_out = True
            else:
                if position.side == 1:
                    sl_hit = lows[i] <= position.sl_price
                    tp_hit = highs[i] >= position.tp_price
                else:
                    sl_hit = highs[i] >= position.sl_price
                    tp_hit = lows[i] <= position.tp_price

                if sl_hit:
                    exit_price = position.sl_price - position.side * (half_spread + broker.slippage_usd)
                    exit_reason = "sl"
                elif tp_hit:
                    exit_price = position.tp_price - position.side * half_spread
                    exit_reason = "tp"
                elif position.bars_held >= max_holding_bars:
                    exit_price = closes[i] - position.side * (half_spread + broker.slippage_usd)
                    exit_reason = "timeout"

                if exit_price is not None and exit_reason is not None:
                    realized_pnl = _calc_pnl(
                        position.side,
                        position.entry_price,
                        exit_price,
                        position.lots,
                        broker.contract_size,
                        position.commission_usd,
                    )
                    balance = max(0.0, balance + realized_pnl)

            if exit_price is not None and exit_reason is not None and realized_pnl is not None:
                trades.append(
                    TradeRecord(
                        entry_time=position.entry_time,
                        exit_time=df.index[i],
                        side=position.side,
                        lots=position.lots,
                        entry_price=position.entry_price,
                        exit_price=exit_price,
                        pnl_usd=realized_pnl,
                        exit_reason=exit_reason,
                        min_lot_override=position.min_lot_override,
                    )
                )
                position = None
                if day_start_balance > 0.0 and (balance - day_start_balance) / day_start_balance >= risk.daily_profit_cap_pct:
                    capped_by_profit_today = True

        # Step 3: End-of-bar Daily Loss Limit (floating + realized equity vs day-start balance).
        floating_pnl = 0.0
        if position is not None:
            floating_pnl = _calc_pnl(
                position.side,
                position.entry_price,
                closes[i],
                position.lots,
                broker.contract_size,
                position.commission_usd,
            )

        mtm_equity = max(0.0, balance + floating_pnl) if stopped_out else (balance + floating_pnl)
        if not stopped_out and day_start_balance > 0.0:
            daily_ret = (mtm_equity - day_start_balance) / day_start_balance
            if daily_ret <= risk.daily_loss_limit_pct:
                if position is not None:
                    exit_price_dl = closes[i] - position.side * (half_spread + broker.slippage_usd)
                    realized_dl = _calc_pnl(
                        position.side,
                        position.entry_price,
                        exit_price_dl,
                        position.lots,
                        broker.contract_size,
                        position.commission_usd,
                    )
                    balance = max(0.0, balance + realized_dl)
                    trades.append(
                        TradeRecord(
                            entry_time=position.entry_time,
                            exit_time=df.index[i],
                            side=position.side,
                            lots=position.lots,
                            entry_price=position.entry_price,
                            exit_price=exit_price_dl,
                            pnl_usd=realized_dl,
                            exit_reason="daily_loss",
                            min_lot_override=position.min_lot_override,
                        )
                    )
                    position = None
                    mtm_equity = balance
                halted_by_loss_today = True

        equity_values[i] = max(0.0, mtm_equity) if stopped_out else mtm_equity

        # Step 4: Queue signal on bar i for execution on bar i + 1 (if flat & not halted/capped).
        if position is None and not stopped_out and sig_vals[i] in (1, -1):
            if halted_by_loss_today:
                blocked_by_loss_count += 1
            elif capped_by_profit_today:
                blocked_by_cap_count += 1
            else:
                pending_signal = int(sig_vals[i])
                pending_atr = float(atr_vals[i])

    final_equity = float(equity_values[-1])
    if stopped_out:
        final_equity = max(0.0, final_equity)

    return BacktestResult(
        initial_balance=float(initial_balance),
        final_equity=final_equity,
        equity_curve=pd.Series(equity_values, index=df.index, name="equity"),
        trades=trades,
        stopped_out=stopped_out,
        min_lot_override_count=min_lot_override_count,
        blocked_by_cap_count=blocked_by_cap_count,
        blocked_by_loss_count=blocked_by_loss_count,
    )


def compute_metrics(result: BacktestResult) -> dict[str, float]:
    """Compute summary performance and risk metrics from a ``BacktestResult``."""
    net_return_pct = (
        (result.final_equity - result.initial_balance) / result.initial_balance
        if result.initial_balance > 0.0
        else 0.0
    )

    if len(result.equity_curve) > 0:
        eq = result.equity_curve.to_numpy(dtype=float)
        peaks = np.maximum.accumulate(eq)
        drawdowns = np.where(peaks > 0.0, (peaks - eq) / peaks, 0.0)
        max_drawdown_pct = float(np.max(drawdowns))
    else:
        max_drawdown_pct = 0.0

    trade_count = len(result.trades)
    if trade_count == 0:
        return {
            "net_return_pct": float(net_return_pct),
            "profit_factor": 0.0,
            "max_drawdown_pct": max_drawdown_pct,
            "win_rate": 0.0,
            "trade_count": 0.0,
            "expectancy_usd": 0.0,
            "stopped_out": 1.0 if result.stopped_out else 0.0,
            "min_lot_override_count": float(result.min_lot_override_count),
        }

    pnls = np.array([t.pnl_usd for t in result.trades], dtype=float)
    wins = pnls[pnls > 0.0]
    losses = pnls[pnls < 0.0]

    gross_profit = float(np.sum(wins))
    gross_loss = float(np.abs(np.sum(losses)))
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    return {
        "net_return_pct": float(net_return_pct),
        "profit_factor": float(profit_factor),
        "max_drawdown_pct": max_drawdown_pct,
        "win_rate": float(len(wins) / trade_count),
        "trade_count": float(trade_count),
        "expectancy_usd": float(np.mean(pnls)),
        "stopped_out": 1.0 if result.stopped_out else 0.0,
        "min_lot_override_count": float(result.min_lot_override_count),
    }
