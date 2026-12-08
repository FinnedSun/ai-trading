"""Print a post-mortem summary from the SQLite trading journal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from xauusd_lab.journal import TradingJournal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize Demo trading performance and losing trades.")
    parser.add_argument("--db-file", type=Path, default=Path("artifacts/trading_journal.db"))
    args = parser.parse_args(argv)

    if not args.db_file.exists():
        print(f"No journal database found at {args.db_file}")
        return 0

    journal = TradingJournal(args.db_file)
    summary = journal.summarize()
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
