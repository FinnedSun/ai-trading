"""CLI entrypoint for running the locked-vault Phase 1 XAU/USD Research Lab."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_lab.config import RiskConfig, load_broker_profile
from xauusd_lab.data import fetch_yfinance_fallback, load_mt5_csv
from xauusd_lab.experiment import run_phase1_lab
from xauusd_lab.mt5_mcp import MT5MCPClient, load_mt5_mcp_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the locked-vault Phase 1 XAU/USD Research Lab and generate Go/No-Go scorecards."
    )
    parser.add_argument("--m15-csv", type=Path, default=None, help="Path to MT5 M15 OHLCV CSV.")
    parser.add_argument("--h1-csv", type=Path, default=None, help="Optional path to MT5 H1 OHLCV CSV.")
    parser.add_argument("--h4-csv", type=Path, default=None, help="Optional path to MT5 H4 OHLCV CSV.")
    parser.add_argument(
        "--broker-json",
        type=Path,
        default=None,
        help="Optional JSON file overriding FinexBrokerProfile defaults.",
    )
    parser.add_argument(
        "--yfinance-fallback",
        action="store_true",
        help="Fetch GC=F 15m data via yfinance when --m15-csv is not provided.",
    )
    parser.add_argument(
        "--mt5-mcp",
        action="store_true",
        help="Fetch M15/H1/H4 bars and calibrated Finex broker specs directly via MT5 Terminal MCP.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="XAUUSD",
        help="Symbol name in MT5 Market Watch when using --mt5-mcp (default: XAUUSD).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=365,
        help="Lookback days for --mt5-mcp history fetch (default: 365).",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default="M15",
        choices=["M1", "M15", "H1"],
        help="Primary execution timeframe for --mt5-mcp (M1, M15, or H1, default: M15).",
    )
    parser.add_argument("--tp-mult", type=float, default=1.5, help="Triple-Barrier TP ATR multiplier (default: 1.5).")
    parser.add_argument("--sl-mult", type=float, default=1.0, help="Triple-Barrier SL ATR multiplier (default: 1.0).")
    parser.add_argument("--max-holding-bars", type=int, default=24, help="Max holding bars (default: 24).")
    parser.add_argument("--prob-threshold", type=float, default=None, help="Optional ML probability threshold override.")
    parser.add_argument("--risk-per-trade", type=float, default=0.01, help="Risk per trade fraction (default: 0.01).")
    parser.add_argument(
        "--period",
        type=str,
        default="60d",
        help="Lookback period for --yfinance-fallback (default: 60d).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/phase1"),
        help="Directory to write scorecard.md, scorecard.json, and winner_model.pkl.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    broker = load_broker_profile(args.broker_json)

    if args.mt5_mcp:
        url, token = load_mt5_mcp_env()
        client = MT5MCPClient(url=url, token=token)
        if args.broker_json is None:
            broker, info = client.get_finex_profile(args.symbol)
            print(
                f"MT5 MCP calibrated {broker.symbol} on {info['server']}: "
                f"spread=${broker.typical_spread_usd:.2f}, 0.01lot_margin=${info['margin_001_lot']:.2f}, "
                f"leverage=1:{broker.max_leverage}, balance=${info['balance']:.2f}"
            )
        end_utc = datetime.now(timezone.utc) + timedelta(hours=broker.server_utc_offset_hours + 1)
        start_utc = end_utc - timedelta(days=args.days)
        dt_from = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        dt_to = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        if args.timeframe == "M1":
            df_m15 = client.fetch_bars(
                args.symbol, "M1", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
            df_h1 = client.fetch_bars(
                args.symbol, "M5", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
            df_h4 = client.fetch_bars(
                args.symbol, "M15", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
        elif args.timeframe == "H1":
            df_m15 = client.fetch_bars(
                args.symbol, "H1", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
            df_h1 = client.fetch_bars(
                args.symbol, "H4", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
            df_h4 = client.fetch_bars(
                args.symbol, "D1", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
        else:
            df_m15 = client.fetch_bars(
                args.symbol, "M15", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
            df_h1 = client.fetch_bars(
                args.symbol, "H1", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
            df_h4 = client.fetch_bars(
                args.symbol, "H4", dt_from, dt_to, server_utc_offset_hours=broker.server_utc_offset_hours
            )
    elif args.m15_csv is not None:
        df_m15 = load_mt5_csv(args.m15_csv, server_utc_offset_hours=broker.server_utc_offset_hours)
        df_h1 = (
            load_mt5_csv(args.h1_csv, server_utc_offset_hours=broker.server_utc_offset_hours)
            if args.h1_csv is not None
            else None
        )
        df_h4 = (
            load_mt5_csv(args.h4_csv, server_utc_offset_hours=broker.server_utc_offset_hours)
            if args.h4_csv is not None
            else None
        )
    elif args.yfinance_fallback:
        df_m15 = fetch_yfinance_fallback(symbol="GC=F", period=args.period, interval="15m")
        df_h1 = None
        df_h4 = None
    else:
        parser.error("Provide --mt5-mcp, --m15-csv, or --yfinance-fallback.")
        return 2

    risk = RiskConfig(risk_per_trade_pct=args.risk_per_trade)
    scorecard_path = run_phase1_lab(
        df_m15=df_m15,
        df_h1=df_h1,
        df_h4=df_h4,
        output_dir=args.output_dir,
        broker=broker,
        risk=risk,
        max_holding_bars=args.max_holding_bars,
        tp_atr_mult=args.tp_mult,
        sl_atr_mult=args.sl_mult,
        prob_threshold=args.prob_threshold,
    )
    print(scorecard_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
