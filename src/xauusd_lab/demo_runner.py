"""Phase 2 autonomous Finex MT5 Demo runner via native MT5 Terminal MCP."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from xauusd_lab.config import RiskConfig
from xauusd_lab.features import build_features
from xauusd_lab.journal import TradingJournal
from xauusd_lab.news_calendar import build_blackout_mask, load_news_events

_SNAPSHOT_FEATURES = (
    "rsi_14",
    "adx_14",
    "ema_trend",
    "atr_pct_rank_50",
    "swing_high_dist_20",
    "swing_low_dist_20",
    "fvg_imbalance",
    "bb_z_20",
)


@dataclass(frozen=True)
class DemoBotConfig:
    """Strategy and execution parameters for the autonomous Demo runner."""

    symbol: str = "XAUUSD"
    timeframe: str = "H1"
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.0
    max_holding_bars: int = 36
    history_days: int = 45
    comment: str = "xauusd_lab_h1"


@dataclass
class DemoState:
    """Persisted daily risk-gate and idempotency state."""

    server_date: str
    day_start_balance: float
    halted_by_cap: bool = False
    halted_by_loss: bool = False
    last_processed_bar_utc: str | None = None


def _load_state(state_path: Path, server_date: str, balance: float) -> DemoState:
    if state_path.exists():
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if raw.get("server_date") == server_date:
            return DemoState(
                server_date=server_date,
                day_start_balance=float(raw.get("day_start_balance", balance)),
                halted_by_cap=bool(raw.get("halted_by_cap", False)),
                halted_by_loss=bool(raw.get("halted_by_loss", False)),
                last_processed_bar_utc=raw.get("last_processed_bar_utc"),
            )
        return DemoState(
            server_date=server_date,
            day_start_balance=balance,
            halted_by_cap=False,
            halted_by_loss=False,
            last_processed_bar_utc=raw.get("last_processed_bar_utc"),
        )
    return DemoState(server_date=server_date, day_start_balance=balance)


def _save_state(state_path: Path, state: DemoState) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")


def _append_log(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def _position_ticket(pos: dict[str, Any]) -> str:
    """Return the position ticket from MT5 MCP records (field is position_id on Finex)."""
    return str(pos.get("position_id") or pos.get("ticket") or pos.get("position_ticket") or "")


def _round_lot(raw_lots: float, min_lot: float, lot_step: float) -> tuple[float, bool]:
    if raw_lots < min_lot:
        return min_lot, True
    steps = math.floor(raw_lots / lot_step)
    return round(max(min_lot, steps * lot_step), 4), False


def run_demo_cycle(
    client: Any,
    model: Any,
    cfg: DemoBotConfig,
    risk: RiskConfig,
    state_path: Path,
    log_path: Path,
    execute: bool = False,
    journal: TradingJournal | None = None,
) -> dict[str, Any]:
    """Execute one deterministic H1 decision cycle against Finex MT5 Demo."""
    broker, info = client.get_finex_profile(cfg.symbol)
    if info.get("account_type", "") != "demo":
        raise RuntimeError(
            f"Refusing to run on non-Demo account (account_type={info.get('account_type')!r})"
        )

    if journal is not None and hasattr(client, "get_history_positions"):
        try:
            history = client.get_history_positions(cfg.symbol, days=30)
            journal.sync_closed_trades(history)
        except Exception:
            pass

    time_info = client.call_tool("get_time_information", {})
    utc_now = pd.Timestamp(time_info["utc_time"])
    if utc_now.tzinfo is None:
        utc_now = utc_now.tz_localize("UTC")
    else:
        utc_now = utc_now.tz_convert("UTC")

    srv_now = pd.Timestamp(time_info["trade_server_last_known_time"])
    server_date = srv_now.strftime("%Y-%m-%d")

    balance = float(info["balance"])
    equity = float(info["equity"])
    margin_free = float(info["margin_free"])
    state = _load_state(state_path, server_date=server_date, balance=balance)

    def _finish(action: str, **extra: Any) -> dict[str, Any]:
        payload = {
            "utc_now": utc_now.isoformat(),
            "server_date": server_date,
            "symbol": cfg.symbol,
            "balance": balance,
            "equity": equity,
            "margin_free": margin_free,
            "spread_usd": float(info.get("spread_usd", 0.0)),
            "day_start_balance": state.day_start_balance,
            "execute": execute,
            "action": action,
            **extra,
        }
        _save_state(state_path, state)
        _append_log(log_path, payload)
        if journal is not None:
            journal.log_cycle(payload)
        return payload

    # 1. Daily Loss Limit (-5% realized + floating equity)
    if state.day_start_balance > 0:
        equity_ret = (equity - state.day_start_balance) / state.day_start_balance
        if state.halted_by_loss or equity_ret <= risk.daily_loss_limit_pct:
            state.halted_by_loss = True
            closed_tickets: list[str] = []
            if execute:
                for pos in client.get_open_positions(cfg.symbol):
                    ticket = _position_ticket(pos)
                    if ticket:
                        client.close_position(cfg.symbol, ticket)
                        closed_tickets.append(ticket)
            return _finish("HALT_DAILY_LOSS", equity_return_pct=equity_ret, closed_tickets=closed_tickets)

        # 2. Daily Profit Cap (+15% realized PnL)
        realized_ret = (balance - state.day_start_balance) / state.day_start_balance
        if state.halted_by_cap or realized_ret >= risk.daily_profit_cap_pct:
            state.halted_by_cap = True
            return _finish("HALT_DAILY_PROFIT_CAP", realized_return_pct=realized_ret)

    # 3. Open positions & timeout check
    open_positions = client.get_open_positions(cfg.symbol)
    if len(open_positions) >= risk.max_open_positions:
        pos = open_positions[0]
        pos_time_raw = pos.get("create_time") or pos.get("time") or pos.get("open_time")
        if pos_time_raw:
            pos_srv = pd.Timestamp(pos_time_raw)
            if pos_srv.tzinfo is None:
                pos_utc = (pos_srv - timedelta(hours=broker.server_utc_offset_hours)).tz_localize("UTC")
            else:
                pos_utc = pos_srv.tz_convert("UTC")
            bar_minutes = 1 if cfg.timeframe == "M1" else (15 if cfg.timeframe == "M15" else 60)
            age_bars = (utc_now - pos_utc).total_seconds() / (60.0 * bar_minutes)
            if age_bars >= cfg.max_holding_bars:
                ticket = _position_ticket(pos)
                if execute and ticket:
                    client.close_position(cfg.symbol, ticket)
                    return _finish("CLOSE_TIMEOUT", closed_ticket=ticket, age_bars=age_bars)
        return _finish("HOLD_POSITION_OPEN", open_positions=len(open_positions))

    # 4. Fetch closed bars for configured timeframe (drop forming current bar)
    dt_to = (utc_now + timedelta(hours=broker.server_utc_offset_hours + 1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    lookback_days = min(cfg.history_days, 5) if cfg.timeframe == "M1" else cfg.history_days
    dt_from = (utc_now - timedelta(days=lookback_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    if cfg.timeframe == "M1":
        p_exec, p_mid, p_high = "M1", "M5", "M15"
        f_exec, f_mid, f_high = "1min", "5min", "15min"
    elif cfg.timeframe == "M15":
        p_exec, p_mid, p_high = "M15", "H1", "H4"
        f_exec, f_mid, f_high = "15min", "1h", "4h"
    else:
        p_exec, p_mid, p_high = "H1", "H4", "D1"
        f_exec, f_mid, f_high = "1h", "4h", "1D"

    df_exec = client.fetch_bars(cfg.symbol, p_exec, dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours)
    df_mid = client.fetch_bars(cfg.symbol, p_mid, dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours)
    df_high = client.fetch_bars(cfg.symbol, p_high, dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours)

    df_h1_closed = df_exec[df_exec.index < utc_now.floor(f_exec)]
    df_h4_closed = df_mid[df_mid.index < utc_now.floor(f_mid)]
    df_d1_closed = df_high[df_high.index < utc_now.floor(f_high)]
    if df_h1_closed.empty:
        return _finish("SKIP_NO_CLOSED_BARS")

    last_bar_ts = df_h1_closed.index[-1]
    last_bar_iso = last_bar_ts.isoformat()
    if state.last_processed_bar_utc == last_bar_iso:
        return _finish("SKIP_ALREADY_PROCESSED", closed_bar_utc=last_bar_iso)

    state.last_processed_bar_utc = last_bar_iso

    # 5. Session, news/rollover blackout, and spread gates
    hour = int(utc_now.hour)
    if not (risk.session_start_utc <= hour < risk.session_end_utc):
        return _finish("SKIP_OUTSIDE_SESSION", closed_bar_utc=last_bar_iso, utc_hour=hour)

    events = load_news_events()
    blk = build_blackout_mask(pd.DatetimeIndex([utc_now]), events, risk_config=risk)
    if bool(blk.iloc[0]):
        return _finish("SKIP_NEWS_OR_ROLLOVER_BLACKOUT", closed_bar_utc=last_bar_iso)

    spread_usd = float(info["spread_usd"])
    if spread_usd > risk.max_spread_usd:
        return _finish("SKIP_HIGH_SPREAD", closed_bar_utc=last_bar_iso, spread_usd=spread_usd)

    # 6. Feature engineering & model inference
    X = build_features(df_h1_closed, df_h1=df_h4_closed, df_h4=df_d1_closed)
    if X.empty:
        return _finish("SKIP_INSUFFICIENT_FEATURES", closed_bar_utc=last_bar_iso)

    signal = int(model.predict_signals(X).iloc[-1])
    atr_val = float(X["atr_14"].iloc[-1])
    p_long_val: float | None = None
    p_short_val: float | None = None
    if hasattr(model, "predict_probabilities"):
        p_l, p_s = model.predict_probabilities(X)
        p_long_val = float(p_l.iloc[-1])
        p_short_val = float(p_s.iloc[-1])
    feat_snapshot = {
        k: float(X[k].iloc[-1])
        for k in _SNAPSHOT_FEATURES
        if k in X.columns and math.isfinite(float(X[k].iloc[-1]))
    }

    if signal == 0 or not math.isfinite(atr_val) or atr_val <= 0.0:
        return _finish(
            "HOLD_NO_SIGNAL",
            closed_bar_utc=last_bar_iso,
            signal=signal,
            p_long=p_long_val,
            p_short=p_short_val,
            atr_14=atr_val,
            features=feat_snapshot,
        )

    # 7. Sizing, server-side SL/TP, and margin pre-check
    digits = int(info.get("digits", 2))
    point = float(info.get("point", 0.01))
    min_stop_dist = max(0.0, int(info.get("trade_stops_level", 0)) * point)
    sl_dist = max(cfg.sl_atr_mult * atr_val, min_stop_dist)
    tp_dist = max(cfg.tp_atr_mult * atr_val, min_stop_dist)

    side_str = "buy" if signal == 1 else "sell"
    ref_price = float(info["ask"] if signal == 1 else info["bid"])
    sl_price = round(ref_price - sl_dist if signal == 1 else ref_price + sl_dist, digits)
    tp_price = round(ref_price + tp_dist if signal == 1 else ref_price - tp_dist, digits)

    raw_lots = (balance * risk.risk_per_trade_pct) / (sl_dist * broker.contract_size)
    lots, min_lot_override = _round_lot(raw_lots, broker.min_lot, broker.lot_step)

    margin_needed = float(info.get("margin_001_lot", 7.56)) * (lots / broker.min_lot)
    if margin_free < margin_needed:
        return _finish(
            "SKIP_INSUFFICIENT_MARGIN",
            closed_bar_utc=last_bar_iso,
            signal=signal,
            p_long=p_long_val,
            p_short=p_short_val,
            lots=lots,
            margin_free=margin_free,
            margin_needed=margin_needed,
            needs_topup=True,
            features=feat_snapshot,
        )

    if not execute:
        try:
            check_res = client.check_market_order(cfg.symbol, side_str, lots, sl=sl_price, tp=tp_price)
        except RuntimeError as exc:
            check_res = {"warning": str(exc)}
        return _finish(
            "DRY_RUN_SIGNAL",
            closed_bar_utc=last_bar_iso,
            side=side_str,
            signal=signal,
            p_long=p_long_val,
            p_short=p_short_val,
            lots=lots,
            min_lot_override=min_lot_override,
            ref_price=ref_price,
            sl=sl_price,
            tp=tp_price,
            atr_14=atr_val,
            features=feat_snapshot,
            check_result=check_res,
        )

    check_res = client.check_market_order(cfg.symbol, side_str, lots, sl=sl_price, tp=tp_price)

    order_res = client.send_market_order(
        cfg.symbol,
        side_str,
        lots,
        sl=sl_price,
        tp=tp_price,
        comment=cfg.comment,
    )
    if journal is not None:
        ticket_val = str(
            order_res.get("position")
            or order_res.get("order")
            or order_res.get("deal")
            or f"demo_{last_bar_iso}"
        )
        journal.log_trade_open(
            {
                "ticket": ticket_val,
                "opened_at_utc": utc_now.isoformat(),
                "symbol": cfg.symbol,
                "side": side_str,
                "lots": lots,
                "ref_price": ref_price,
                "entry_price": order_res.get("price", ref_price),
                "sl": sl_price,
                "tp": tp_price,
                "atr_14": atr_val,
                "p_long": p_long_val,
                "p_short": p_short_val,
                "min_lot_override": min_lot_override,
                "features": feat_snapshot,
            }
        )
    return _finish(
        "ORDER_SENT",
        closed_bar_utc=last_bar_iso,
        side=side_str,
        signal=signal,
        p_long=p_long_val,
        p_short=p_short_val,
        lots=lots,
        min_lot_override=min_lot_override,
        ref_price=ref_price,
        sl=sl_price,
        tp=tp_price,
        atr_14=atr_val,
        order_result=order_res,
    )
