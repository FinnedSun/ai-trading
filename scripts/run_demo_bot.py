"""CLI entrypoint for Phase 2 autonomous Finex MT5 Demo trading via native MCP."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_lab.config import RiskConfig
from xauusd_lab.demo_runner import DemoBotConfig, run_demo_cycle
from xauusd_lab.journal import TradingJournal
from xauusd_lab.mt5_mcp import MT5MCPClient, load_mt5_mcp_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous H1 XAU/USD Demo runner for Finex MetaTrader 5 via MT5 MCP."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/phase1_v3/h1_20_p0485/winner_model.pkl"),
        help="Path to the winning Phase 1 model pickle.",
    )
    parser.add_argument("--symbol", type=str, default="XAUUSD", help="MT5 symbol (default: XAUUSD).")
    parser.add_argument("--timeframe", type=str, default="H1", choices=["H1", "M15", "M1"], help="Execution timeframe (H1, M15, or M1).")
    parser.add_argument("--tp-mult", type=float, default=2.0, help="TP ATR multiplier (default: 2.0).")
    parser.add_argument("--sl-mult", type=float, default=1.0, help="SL ATR multiplier (default: 1.0).")
    parser.add_argument("--max-holding-bars", type=int, default=36, help="Max holding bars (default: 36).")
    parser.add_argument("--risk-per-trade", type=float, default=0.005, help="Risk per trade fraction (default: 0.005).")
    parser.add_argument("--daily-loss-limit", type=float, default=-0.05, help="Daily loss limit fraction (default: -0.05).")
    parser.add_argument(
        "--max-session-hours",
        type=float,
        default=0.0,
        help="Optional max runtime in hours before stopping the loop (0 = unlimited).",
    )
    parser.add_argument("--state-file", type=Path, default=Path("artifacts/demo_state.json"))
    parser.add_argument("--log-file", type=Path, default=Path("artifacts/demo_decisions.jsonl"))
    parser.add_argument("--db-file", type=Path, default=Path("artifacts/trading_journal.db"))
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--once", action="store_true", help="Run a single decision cycle and exit.")
    mode_grp.add_argument("--loop", action="store_true", help="Run continuously on every H1 bar close.")
    exec_grp = parser.add_mutually_exclusive_group()
    exec_grp.add_argument("--dry-run", action="store_true", help="Simulate signals & check orders without sending.")
    exec_grp.add_argument("--execute", action="store_true", help="Send real orders to Finex Demo MT5.")
    return parser


def _seconds_until_next_bar(timeframe: str = "H1", offset_seconds: int = 3) -> float:
    now = datetime.now(timezone.utc)
    if timeframe == "M1":
        next_bar = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
        return max(1.0, (next_bar - now).total_seconds() + min(offset_seconds, 2))
    if timeframe == "M15":
        next_min = ((now.minute // 15) + 1) * 15
        if next_min >= 60:
            next_bar = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        else:
            next_bar = now.replace(minute=next_min, second=0, microsecond=0)
        return max(1.0, (next_bar - now).total_seconds() + offset_seconds)
    next_bar = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    return max(1.0, (next_bar - now).total_seconds() + offset_seconds)


def _sleep_countdown(total_seconds: float, timeframe: str) -> None:
    """Sleep with an in-place single-line countdown when running in an interactive terminal."""
    remaining = max(1, int(round(total_seconds)))
    if not sys.stdout.isatty():
        print(f"Sleeping {remaining}s until next {timeframe} close...", flush=True)
        time.sleep(total_seconds)
        return

    end_mono = time.monotonic() + total_seconds
    while True:
        rem = int(max(0, round(end_mono - time.monotonic())))
        print(f"\rSleeping {rem:4d}s until next {timeframe} close...   ", end="", flush=True)
        if rem <= 0:
            break
        time.sleep(min(1.0, max(0.05, end_mono - time.monotonic())))
    print(f"\rChecking next {timeframe} close...                      ", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.model.exists():
        parser.error(f"Model file not found: {args.model}")
        return 2

    with args.model.open("rb") as fh:
        model = pickle.load(fh)

    url, token = load_mt5_mcp_env()
    cfg = DemoBotConfig(
        symbol=args.symbol,
        timeframe=args.timeframe,
        tp_atr_mult=args.tp_mult,
        sl_atr_mult=args.sl_mult,
        max_holding_bars=args.max_holding_bars,
        comment=f"xauusd_lab_{args.timeframe.lower()}",
    )
    risk = RiskConfig(risk_per_trade_pct=args.risk_per_trade, daily_loss_limit_pct=args.daily_loss_limit)
    execute = bool(args.execute)
    journal = TradingJournal(args.db_file)

    if not args.loop:
        client = MT5MCPClient(url=url, token=token)
        result = run_demo_cycle(
            client=client,
            model=model,
            cfg=cfg,
            risk=risk,
            state_path=args.state_file,
            log_path=args.log_file,
            execute=execute,
            journal=journal,
        )
        print(json.dumps(result, indent=2, default=str))
        return 0

    print(f"Starting autonomous {args.timeframe} loop (symbol={args.symbol}, execute={execute})...")
    session_start = datetime.now(timezone.utc)
    while True:
        if args.max_session_hours > 0:
            elapsed_hours = (datetime.now(timezone.utc) - session_start).total_seconds() / 3600.0
            if elapsed_hours >= args.max_session_hours:
                print(f"Session limit reached ({elapsed_hours:.2f}h >= {args.max_session_hours:.2f}h). Stopping.")
                return 0
        try:
            client = MT5MCPClient(url=url, token=token)
            result = run_demo_cycle(
                client=client,
                model=model,
                cfg=cfg,
                risk=risk,
                state_path=args.state_file,
                log_path=args.log_file,
                execute=execute,
                journal=journal,
            )
            print(json.dumps(result, default=str), flush=True)
        except KeyboardInterrupt:
            print("Stopped by user.")
            return 0
        except Exception as exc:
            print(f"[WARN] Cycle error: {exc}", flush=True)

        try:
            wait_s = _seconds_until_next_bar(args.timeframe, offset_seconds=5)
            _sleep_countdown(wait_s, args.timeframe)
        except KeyboardInterrupt:
            print("Stopped by user.")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
