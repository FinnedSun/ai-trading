"""Experimental 1-second tick-momentum Demo bot for collecting live tick-level training data on Finex MT5."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from xauusd_lab.demo_runner import _round_lot
from xauusd_lab.mt5_mcp import MT5MCPClient, load_mt5_mcp_env


def _init_tick_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tick_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket TEXT UNIQUE,
                opened_at_utc TEXT,
                closed_at_utc TEXT,
                symbol TEXT,
                side TEXT,
                lots REAL,
                ref_price REAL,
                entry_price REAL,
                exit_price REAL,
                sl REAL,
                tp REAL,
                spread_entry_usd REAL,
                slippage_entry_usd REAL,
                move_win_usd REAL,
                vel_2s_usd REAL,
                accel_usd REAL,
                tick_count_win INTEGER,
                peak_favorable_usd REAL,
                max_adverse_usd REAL,
                hold_seconds REAL,
                exit_reason TEXT,
                pnl_usd REAL,
                balance_after REAL
            )
            """
        )


def _record_tick_trade(db_path: Path, row: dict[str, Any]) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO tick_trades (
                ticket, opened_at_utc, closed_at_utc, symbol, side, lots,
                ref_price, entry_price, exit_price, sl, tp,
                spread_entry_usd, slippage_entry_usd,
                move_win_usd, vel_2s_usd, accel_usd, tick_count_win,
                peak_favorable_usd, max_adverse_usd, hold_seconds,
                exit_reason, pnl_usd, balance_after
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(row["ticket"]),
                row.get("opened_at_utc"),
                row.get("closed_at_utc"),
                row.get("symbol", "XAUUSD"),
                row.get("side"),
                row.get("lots"),
                row.get("ref_price"),
                row.get("entry_price"),
                row.get("exit_price"),
                row.get("sl"),
                row.get("tp"),
                row.get("spread_entry_usd"),
                row.get("slippage_entry_usd"),
                row.get("move_win_usd"),
                row.get("vel_2s_usd"),
                row.get("accel_usd"),
                row.get("tick_count_win"),
                row.get("peak_favorable_usd"),
                row.get("max_adverse_usd"),
                row.get("hold_seconds"),
                row.get("exit_reason"),
                row.get("pnl_usd"),
                row.get("balance_after"),
            ),
        )


def _fetch_recent_ticks(
    client: MT5MCPClient,
    symbol: str,
    server_offset_hours: int,
    lookback_seconds: int = 30,
) -> list[dict[str, Any]]:
    now_srv = datetime.now(timezone.utc) + timedelta(hours=server_offset_hours)
    dt_from = (now_srv - timedelta(seconds=lookback_seconds)).strftime("%Y-%m-%dT%H:%M:%S")
    dt_to = (now_srv + timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%S")
    res = client.call_tool(
        "get_chart_ticks_history",
        {"symbol": symbol, "datetime_from": dt_from, "datetime_to": dt_to, "limit": 5000},
    )
    hist = res.get("history", []) if isinstance(res, dict) else []
    return hist


def _compute_tick_metrics(ticks: list[dict[str, Any]], win_seconds: int) -> dict[str, float] | None:
    if len(ticks) < 4:
        return None
    parsed: list[tuple[float, float, float, float]] = []
    for t in ticks:
        ts_str = str(t.get("time_ms", ""))
        if not ts_str:
            continue
        ts = datetime.fromisoformat(ts_str).timestamp()
        bid = float(t["bid"])
        ask = float(t["ask"])
        mid = 0.5 * (bid + ask)
        parsed.append((ts, bid, ask, mid))
    if len(parsed) < 4:
        return None
    parsed.sort(key=lambda x: x[0])
    t_now, bid_now, ask_now, mid_now = parsed[-1]

    def _mid_at_offset(sec: float) -> float:
        target = t_now - sec
        best = parsed[0][3]
        for ts, _, _, mid in parsed:
            if ts <= target:
                best = mid
            else:
                break
        return best

    mid_win = _mid_at_offset(float(win_seconds))
    mid_2s = _mid_at_offset(2.0)
    mid_4s = _mid_at_offset(4.0)
    win_count = sum(1 for ts, _, _, _ in parsed if ts >= (t_now - win_seconds))

    vel_2s = mid_now - mid_2s
    vel_prev = mid_2s - mid_4s
    return {
        "bid": bid_now,
        "ask": ask_now,
        "mid": mid_now,
        "spread_usd": ask_now - bid_now,
        "move_win": mid_now - mid_win,
        "vel_2s": vel_2s,
        "accel": vel_2s - vel_prev,
        "tick_count_win": float(win_count),
    }


def _position_ticket(pos: dict[str, Any]) -> str:
    return str(pos.get("position_id") or pos.get("ticket") or pos.get("id") or "")


def _compute_dynamic_lots(
    balance: float,
    margin_free: float,
    risk_pct: float,
    hard_sl_usd: float,
    contract_size: float,
    min_lot: float,
    lot_step: float,
    margin_001_lot: float,
    fixed_lots: float | None = None,
) -> float:
    """Compute lot size from `balance * risk_pct / (SL * contract_size)`, capped by free margin."""
    if fixed_lots is not None and fixed_lots > 0:
        lots, _ = _round_lot(fixed_lots, min_lot, lot_step)
    else:
        risk_usd = max(0.0, balance * risk_pct)
        denom = max(hard_sl_usd * contract_size, 1e-6)
        raw_lots = risk_usd / denom
        lots, _ = _round_lot(raw_lots, min_lot, lot_step)

    margin_per_min = max(margin_001_lot, 0.01)
    max_affordable_lots, _ = _round_lot(
        (max(0.0, margin_free) * 0.85 / margin_per_min) * min_lot,
        min_lot,
        lot_step,
    )
    if margin_free < margin_per_min:
        return 0.0
    return min(lots, max_affordable_lots)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run 1s tick-momentum Demo training bot on Finex MT5.")
    p.add_argument("--symbol", type=str, default="XAUUSD")
    p.add_argument("--lots", type=float, default=None, help="Optional fixed lot override (default: dynamic from --risk-per-trade).")
    p.add_argument("--risk-per-trade", type=float, default=0.15, help="Fraction of balance risked per trade (default: 0.15 = 15%%).")
    p.add_argument("--win-seconds", type=int, default=10, help="Lookback window in seconds for move trigger.")
    p.add_argument("--trigger-usd", type=float, default=1.50, help="Minimum price move in win-seconds to enter.")
    p.add_argument("--trail-usd", type=float, default=0.75, help="Trailing pullback exit in USD.")
    p.add_argument("--hard-sl-usd", type=float, default=3.00, help="Server-side SL distance in USD.")
    p.add_argument("--hard-tp-usd", type=float, default=6.00, help="Server-side TP distance in USD.")
    p.add_argument("--max-hold-seconds", type=int, default=60, help="Max hold duration before forced exit.")
    p.add_argument("--cooldown-seconds", type=int, default=10, help="Cooldown after exit.")
    p.add_argument("--max-spread", type=float, default=0.60, help="Max allowed spread in USD.")
    p.add_argument("--daily-loss-limit", type=float, default=-0.30, help="Stop session if drawdown exceeds limit.")
    p.add_argument("--max-session-hours", type=float, default=3.0, help="Max session duration in hours.")
    p.add_argument("--db-file", type=Path, default=Path("artifacts/tick_training.db"))
    p.add_argument("--execute", action="store_true", help="Send real orders on Demo MT5.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    url, token = load_mt5_mcp_env()
    client = MT5MCPClient(url, token)

    profile, info = client.get_finex_profile(args.symbol)
    if str(info.get("account_type", "")).lower() != "demo":
        raise RuntimeError(f"Refusing to run on non-demo account: {info.get('account_type')}")

    _init_tick_db(args.db_file)
    digits = int(info.get("digits", 2))
    start_balance = float(info["balance"])
    margin_001 = float(info.get("margin_001_lot", 7.56))
    est_lots = _compute_dynamic_lots(
        balance=start_balance,
        margin_free=float(info["margin_free"]),
        risk_pct=args.risk_per_trade,
        hard_sl_usd=args.hard_sl_usd,
        contract_size=profile.contract_size,
        min_lot=profile.min_lot,
        lot_step=profile.lot_step,
        margin_001_lot=margin_001,
        fixed_lots=args.lots,
    )
    session_start = datetime.now(timezone.utc)
    cooldown_until = 0.0
    active_trade: dict[str, Any] | None = None

    print(
        f"Starting 1s tick-momentum training bot on {info.get('server')} (DEMO) | "
        f"balance=${start_balance:.2f} | risk={args.risk_per_trade*100:.1f}% (~{est_lots:.2f} lot) | "
        f"win={args.win_seconds}s trigger=${args.trigger_usd:.2f} trail=${args.trail_usd:.2f} execute={bool(args.execute)}",
        flush=True,
    )

    while True:
        elapsed_h = (datetime.now(timezone.utc) - session_start).total_seconds() / 3600.0
        if args.max_session_hours > 0 and elapsed_h >= args.max_session_hours:
            print(f"Session limit reached ({elapsed_h:.2f}h). Stopping.", flush=True)
            return 0

        try:
            _, info = client.get_finex_profile(args.symbol)
            bal = float(info["balance"])
            if (bal - start_balance) / max(start_balance, 1.0) <= args.daily_loss_limit:
                print(f"Session loss limit hit: balance=${bal:.2f} vs start=${start_balance:.2f}. Stopping.", flush=True)
                return 0

            ticks = _fetch_recent_ticks(
                client,
                args.symbol,
                server_offset_hours=profile.server_utc_offset_hours,
                lookback_seconds=max(30, args.win_seconds + 15),
            )
            m = _compute_tick_metrics(ticks, win_seconds=args.win_seconds)
            if m is None:
                time.sleep(1.0)
                continue

            now_mono = time.monotonic()
            open_pos = client.get_open_positions(args.symbol)

            # Reconcile if our active_trade was closed server-side (SL/TP hit)
            if active_trade is not None and not open_pos:
                hist = client.get_history_positions(args.symbol, days=2)
                matched = next((h for h in hist if _position_ticket(h) == active_trade["ticket"]), None)
                pnl = float(matched.get("profit", 0.0)) if matched else 0.0
                exit_px = float(matched.get("price_current") or matched.get("price_close") or m["mid"]) if matched else m["mid"]
                active_trade["closed_at_utc"] = datetime.now(timezone.utc).isoformat()
                active_trade["exit_price"] = exit_px
                active_trade["hold_seconds"] = round(now_mono - active_trade["entry_mono"], 2)
                active_trade["exit_reason"] = "SERVER_SL_TP"
                active_trade["pnl_usd"] = pnl
                active_trade["balance_after"] = bal
                _record_tick_trade(args.db_file, active_trade)
                print(json.dumps({"event": "EXIT_SERVER", "ticket": active_trade["ticket"], "pnl": pnl, "bal": bal}), flush=True)
                active_trade = None
                cooldown_until = now_mono + args.cooldown_seconds

            # Manage active trade (deceleration / trailing / max hold exit)
            elif active_trade is not None and open_pos:
                side = active_trade["side"]
                entry_px = float(active_trade["entry_price"])
                cur_px = m["bid"] if side == "buy" else m["ask"]
                favorable = (cur_px - entry_px) if side == "buy" else (entry_px - cur_px)
                active_trade["peak_favorable_usd"] = max(float(active_trade["peak_favorable_usd"]), favorable)
                active_trade["max_adverse_usd"] = min(float(active_trade["max_adverse_usd"]), favorable)
                hold_s = now_mono - active_trade["entry_mono"]

                decel = (
                    (side == "buy" and ((m["vel_2s"] < 0.0 and active_trade["peak_favorable_usd"] > 0.25) or m["vel_2s"] < -0.35))
                    or (side == "sell" and ((m["vel_2s"] > 0.0 and active_trade["peak_favorable_usd"] > 0.25) or m["vel_2s"] > 0.35))
                )
                hit_trail = (active_trade["peak_favorable_usd"] - favorable) >= args.trail_usd
                hit_time = hold_s >= args.max_hold_seconds

                if decel or hit_trail or hit_time:
                    reason = "DECEL" if decel else ("TRAIL" if hit_trail else "MAX_HOLD")
                    client.close_position(args.symbol, active_trade["ticket"])
                    time.sleep(0.3)
                    hist = client.get_history_positions(args.symbol, days=2)
                    matched = next((h for h in hist if _position_ticket(h) == active_trade["ticket"]), None)
                    pnl = float(matched.get("profit", 0.0)) if matched else round(favorable * float(active_trade["lots"]) * profile.contract_size, 2)
                    _, info_after = client.get_finex_profile(args.symbol)
                    active_trade["closed_at_utc"] = datetime.now(timezone.utc).isoformat()
                    active_trade["exit_price"] = cur_px
                    active_trade["hold_seconds"] = round(hold_s, 2)
                    active_trade["exit_reason"] = reason
                    active_trade["pnl_usd"] = pnl
                    active_trade["balance_after"] = float(info_after["balance"])
                    _record_tick_trade(args.db_file, active_trade)
                    print(json.dumps({"event": "EXIT", "reason": reason, "ticket": active_trade["ticket"], "pnl": pnl, "hold_s": round(hold_s, 1), "bal": active_trade["balance_after"]}), flush=True)
                    active_trade = None
                    cooldown_until = now_mono + args.cooldown_seconds

            # Look for new entry when flat
            elif not open_pos and now_mono >= cooldown_until and m["spread_usd"] <= args.max_spread:
                side: str | None = None
                if m["move_win"] >= args.trigger_usd and m["vel_2s"] > 0.15:
                    side = "buy"
                elif m["move_win"] <= -args.trigger_usd and m["vel_2s"] < -0.15:
                    side = "sell"

                if side is not None:
                    lots_to_use = _compute_dynamic_lots(
                        balance=bal,
                        margin_free=float(info["margin_free"]),
                        risk_pct=args.risk_per_trade,
                        hard_sl_usd=args.hard_sl_usd,
                        contract_size=profile.contract_size,
                        min_lot=profile.min_lot,
                        lot_step=profile.lot_step,
                        margin_001_lot=float(info.get("margin_001_lot", margin_001)),
                        fixed_lots=args.lots,
                    )
                    if lots_to_use <= 0:
                        time.sleep(1.0)
                        continue
                    ref_px = m["ask"] if side == "buy" else m["bid"]
                    sl = round(ref_px - args.hard_sl_usd if side == "buy" else ref_px + args.hard_sl_usd, digits)
                    tp = round(ref_px + args.hard_tp_usd if side == "buy" else ref_px - args.hard_tp_usd, digits)
                    if args.execute:
                        client.check_market_order(args.symbol, side, lots_to_use, sl=sl, tp=tp)
                        send_res = client.send_market_order(args.symbol, side, lots_to_use, sl=sl, tp=tp, comment="tick_mom_train")
                        pos_after = client.get_open_positions(args.symbol)
                        pos0 = pos_after[0] if pos_after else {}
                        ticket = _position_ticket(pos0) or str(send_res.get("order") or send_res.get("deal") or "")
                        entry_px = float(pos0.get("price_open") or send_res.get("price") or ref_px)
                        slip = (entry_px - ref_px) if side == "buy" else (ref_px - entry_px)
                        active_trade = {
                            "ticket": ticket,
                            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
                            "symbol": args.symbol,
                            "side": side,
                            "lots": lots_to_use,
                            "ref_price": ref_px,
                            "entry_price": entry_px,
                            "sl": sl,
                            "tp": tp,
                            "spread_entry_usd": round(m["spread_usd"], 4),
                            "slippage_entry_usd": round(slip, 4),
                            "move_win_usd": round(m["move_win"], 4),
                            "vel_2s_usd": round(m["vel_2s"], 4),
                            "accel_usd": round(m["accel"], 4),
                            "tick_count_win": int(m["tick_count_win"]),
                            "peak_favorable_usd": 0.0,
                            "max_adverse_usd": 0.0,
                            "entry_mono": now_mono,
                        }
                        print(json.dumps({"event": "ENTRY", "ticket": ticket, "side": side, "lots": lots_to_use, "entry": entry_px, "move": round(m["move_win"], 2), "vel_2s": round(m["vel_2s"], 2)}), flush=True)
        except KeyboardInterrupt:
            print("Stopped by user.", flush=True)
            return 0
        except Exception as exc:
            print(f"[WARN] {exc}", flush=True)

        time.sleep(1.0)


if __name__ == "__main__":
    raise SystemExit(main())
