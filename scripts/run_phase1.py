"""CLI entrypoint for running the locked-vault Phase 1 XAU/USD Research Lab."""

from __future__ import annotations

import argparse
from pathlib import Path

from xauusd_lab.config import load_broker_profile
from xauusd_lab.data import fetch_yfinance_fallback, load_mt5_csv
from xauusd_lab.experiment import run_phase1_lab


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

    if args.m15_csv is not None:
        df_m15 = load_mt5_csv(args.m15_csv, server_utc_offset_hours=broker.server_utc_offset_hours)
    elif args.yfinance_fallback:
        df_m15 = fetch_yfinance_fallback(symbol="GC=F", period=args.period, interval="15m")
    else:
        parser.error("Provide either --m15-csv or --yfinance-fallback.")
        return 2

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

    scorecard_path = run_phase1_lab(
        df_m15=df_m15,
        df_h1=df_h1,
        df_h4=df_h4,
        output_dir=args.output_dir,
        broker=broker,
    )
    print(scorecard_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
