"""Local SQLite trade journal and post-mortem diagnostic database."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class TradingJournal:
    """Stores every H1 cycle, feature snapshot, order, and closed MT5 outcome in SQLite."""

    def __init__(self, db_path: Path | str = Path("artifacts/trading_journal.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cycles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    utc_now TEXT NOT NULL,
                    server_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    closed_bar_utc TEXT,
                    balance REAL,
                    equity REAL,
                    margin_free REAL,
                    spread_usd REAL,
                    signal INTEGER,
                    p_long REAL,
                    p_short REAL,
                    atr_14 REAL,
                    action TEXT NOT NULL,
                    reason_json TEXT,
                    features_json TEXT
                );

                CREATE TABLE IF NOT EXISTS trades (
                    ticket TEXT PRIMARY KEY,
                    opened_at_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    lots REAL NOT NULL,
                    ref_price REAL,
                    entry_price REAL,
                    sl REAL,
                    tp REAL,
                    atr_14 REAL,
                    p_long REAL,
                    p_short REAL,
                    min_lot_override INTEGER DEFAULT 0,
                    closed_at_utc TEXT,
                    exit_price REAL,
                    pnl_usd REAL,
                    commission_usd REAL DEFAULT 0.0,
                    swap_usd REAL DEFAULT 0.0,
                    slippage_usd REAL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    features_json TEXT
                );
                """
            )

    def log_cycle(self, record: dict[str, Any]) -> int:
        features = record.get("features")
        reason_extra = {
            k: v
            for k, v in record.items()
            if k
            not in {
                "utc_now",
                "server_date",
                "symbol",
                "closed_bar_utc",
                "balance",
                "equity",
                "margin_free",
                "spread_usd",
                "signal",
                "p_long",
                "p_short",
                "atr_14",
                "action",
                "features",
            }
        }
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO cycles (
                    utc_now, server_date, symbol, closed_bar_utc, balance, equity,
                    margin_free, spread_usd, signal, p_long, p_short, atr_14,
                    action, reason_json, features_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record.get("utc_now", "")),
                    str(record.get("server_date", "")),
                    str(record.get("symbol", "")),
                    record.get("closed_bar_utc"),
                    record.get("balance"),
                    record.get("equity"),
                    record.get("margin_free"),
                    record.get("spread_usd"),
                    record.get("signal"),
                    record.get("p_long"),
                    record.get("p_short"),
                    record.get("atr_14"),
                    str(record.get("action", "")),
                    json.dumps(reason_extra, default=str),
                    json.dumps(features or {}, default=str),
                ),
            )
            return int(cur.lastrowid or 0)

    def log_trade_open(self, trade: dict[str, Any]) -> None:
        ticket = str(trade["ticket"])
        ref_price = trade.get("ref_price")
        entry_price = trade.get("entry_price", ref_price)
        side = str(trade["side"]).lower()
        slippage = 0.0
        if ref_price is not None and entry_price is not None:
            slippage = (
                float(entry_price) - float(ref_price)
                if side == "buy"
                else float(ref_price) - float(entry_price)
            )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    ticket, opened_at_utc, symbol, side, lots, ref_price, entry_price,
                    sl, tp, atr_14, p_long, p_short, min_lot_override, slippage_usd,
                    status, features_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (
                    ticket,
                    str(trade["opened_at_utc"]),
                    str(trade["symbol"]),
                    side,
                    float(trade["lots"]),
                    ref_price,
                    entry_price,
                    trade.get("sl"),
                    trade.get("tp"),
                    trade.get("atr_14"),
                    trade.get("p_long"),
                    trade.get("p_short"),
                    1 if trade.get("min_lot_override") else 0,
                    slippage,
                    json.dumps(trade.get("features") or {}, default=str),
                ),
            )

    def sync_closed_trades(self, history_positions: list[dict[str, Any]]) -> int:
        if not history_positions:
            return 0
        updated = 0
        with self._connect() as conn:
            for item in history_positions:
                ticket_raw = item.get("position_id") or item.get("ticket") or item.get("id")
                if not ticket_raw:
                    continue
                ticket = str(ticket_raw)
                profit = float(item.get("profit", 0.0))
                commission = float(item.get("commission", 0.0))
                swap = float(item.get("swap", 0.0))
                net_pnl = profit + commission + swap
                closed_at = str(item.get("time_close") or item.get("close_time") or "")
                exit_price = item.get("price_close") or item.get("close_price")
                cur = conn.execute(
                    """
                    UPDATE trades
                    SET closed_at_utc = ?, exit_price = ?, pnl_usd = ?,
                        commission_usd = ?, swap_usd = ?, status = 'CLOSED'
                    WHERE ticket = ? AND status != 'CLOSED'
                    """,
                    (
                        closed_at,
                        float(exit_price) if exit_price is not None else None,
                        net_pnl,
                        commission,
                        swap,
                        ticket,
                    ),
                )
                updated += cur.rowcount
        return updated

    def summarize(self) -> dict[str, Any]:
        with self._connect() as conn:
            total_cycles = int(conn.execute("SELECT COUNT(*) FROM cycles").fetchone()[0])
            action_rows = conn.execute(
                "SELECT action, COUNT(*) AS cnt FROM cycles GROUP BY action ORDER BY cnt DESC"
            ).fetchall()
            trades_rows = conn.execute("SELECT * FROM trades ORDER BY opened_at_utc DESC").fetchall()

        closed = [r for r in trades_rows if r["status"] == "CLOSED"]
        open_count = len(trades_rows) - len(closed)
        pnls = [float(r["pnl_usd"] or 0.0) for r in closed]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
        slippages = [float(r["slippage_usd"] or 0.0) for r in trades_rows]

        losing_sample = []
        for r in closed:
            if float(r["pnl_usd"] or 0.0) < 0:
                losing_sample.append(
                    {
                        "ticket": r["ticket"],
                        "side": r["side"],
                        "pnl_usd": float(r["pnl_usd"]),
                        "p_long": r["p_long"],
                        "p_short": r["p_short"],
                        "atr_14": r["atr_14"],
                        "features": json.loads(r["features_json"] or "{}"),
                    }
                )
            if len(losing_sample) >= 10:
                break

        return {
            "total_cycles": total_cycles,
            "actions_breakdown": {r["action"]: int(r["cnt"]) for r in action_rows},
            "total_trades": len(trades_rows),
            "open_trades": open_count,
            "closed_trades": len(closed),
            "win_rate": (len(wins) / len(closed)) if closed else 0.0,
            "net_pnl_usd": sum(pnls),
            "profit_factor": profit_factor,
            "avg_slippage_usd": (sum(slippages) / len(slippages)) if slippages else 0.0,
            "losing_trades_sample": losing_sample,
        }
