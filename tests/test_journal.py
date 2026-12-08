"""Tests for SQLite TradingJournal and MT5 history reconciliation."""

from __future__ import annotations

from pathlib import Path

from xauusd_lab.journal import TradingJournal


def test_journal_logs_cycles_trades_syncs_history_and_summarizes(tmp_path: Path):
    db_path = tmp_path / "journal.db"
    journal = TradingJournal(db_path)

    row_id = journal.log_cycle(
        {
            "utc_now": "2026-12-08T08:00:05+00:00",
            "server_date": "2026-12-08",
            "symbol": "XAUUSD",
            "closed_bar_utc": "2026-12-08T07:00:00+00:00",
            "balance": 13.48,
            "equity": 13.48,
            "margin_free": 13.48,
            "spread_usd": 0.18,
            "signal": -1,
            "p_long": 0.25,
            "p_short": 0.52,
            "atr_14": 18.8,
            "action": "ORDER_SENT",
            "features": {"rsi_14": 42.1, "adx_14": 26.5},
        }
    )
    assert row_id >= 1

    journal.log_trade_open(
        {
            "ticket": "1001",
            "opened_at_utc": "2026-12-08T08:00:05+00:00",
            "symbol": "XAUUSD",
            "side": "sell",
            "lots": 0.01,
            "ref_price": 3780.81,
            "entry_price": 3780.75,
            "sl": 3799.61,
            "tp": 3743.20,
            "atr_14": 18.8,
            "p_long": 0.25,
            "p_short": 0.52,
            "min_lot_override": True,
            "features": {"rsi_14": 42.1, "adx_14": 26.5},
        }
    )
    journal.log_trade_open(
        {
            "ticket": "1002",
            "opened_at_utc": "2026-12-08T10:00:05+00:00",
            "symbol": "XAUUSD",
            "side": "buy",
            "lots": 0.01,
            "ref_price": 3760.00,
            "entry_price": 3760.10,
            "sl": 3745.00,
            "tp": 3790.00,
            "atr_14": 15.0,
            "p_long": 0.54,
            "p_short": 0.20,
            "min_lot_override": True,
            "features": {"rsi_14": 58.0, "adx_14": 30.0},
        }
    )

    synced = journal.sync_closed_trades(
        [
            {
                "position_id": 1001,
                "time_close": "2026-12-08T11:00:00Z",
                "price_close": 3743.20,
                "profit": 37.55,
                "commission": 0.0,
                "swap": -0.10,
            },
            {
                "ticket": "1002",
                "time_close": "2026-12-08T12:00:00Z",
                "price_close": 3745.00,
                "profit": -15.10,
                "commission": 0.0,
                "swap": 0.0,
            },
        ]
    )
    assert synced == 2

    summary = journal.summarize()
    assert summary["total_cycles"] == 1
    assert summary["total_trades"] == 2
    assert summary["open_trades"] == 0
    assert summary["closed_trades"] == 2
    assert summary["win_rate"] == 0.5
    assert round(summary["net_pnl_usd"], 2) == 22.35
    assert round(summary["profit_factor"], 2) == round(37.45 / 15.10, 2)
    assert len(summary["losing_trades_sample"]) == 1
    assert summary["losing_trades_sample"][0]["ticket"] == "1002"
    assert summary["losing_trades_sample"][0]["features"]["rsi_14"] == 58.0
