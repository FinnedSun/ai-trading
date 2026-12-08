import pandas as pd
import pytest

from xauusd_lab.backtester import compute_metrics, simulate_strategy
from xauusd_lab.config import FinexBrokerProfile, RiskConfig


def _make_bars(rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    idx = pd.DatetimeIndex([r[0] for r in rows], tz="UTC")
    return pd.DataFrame(
        [(r[1], r[2], r[3], r[4], 100) for r in rows],
        columns=["open", "high", "low", "close", "volume"],
        index=idx,
    )


def test_backtester_resolves_same_bar_tp_sl_as_sl():
    df = _make_bars([
        ("2026-10-01 10:00", 2600, 2601, 2599, 2600),
        ("2026-10-01 10:15", 2600, 2610, 2590, 2605),  # hits both SL and TP
        ("2026-10-01 10:30", 2605, 2606, 2604, 2605),
    ])
    sig = pd.Series([1, 0, 0], index=df.index)
    atr = pd.Series([2.0, 2.0, 2.0], index=df.index)
    blk = pd.Series([False, False, False], index=df.index)
    res = simulate_strategy(df, sig, atr, blk, 1000.0, FinexBrokerProfile(), RiskConfig())
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "sl"
    assert res.trades[0].pnl_usd < 0


def test_twelve_dollar_account_triggers_stop_out_and_logs_override():
    df = _make_bars([
        ("2026-10-01 10:00", 2600, 2601, 2599, 2600),
        ("2026-10-01 10:15", 2600, 2600.5, 2588.0, 2589.0),  # -$12 drop on 0.01 lot -> stop out
        ("2026-10-01 10:30", 2589, 2590, 2588, 2589),
    ])
    sig = pd.Series([1, 1, 0], index=df.index)
    atr = pd.Series([2.0, 2.0, 2.0], index=df.index)
    blk = pd.Series([False, False, False], index=df.index)
    res = simulate_strategy(df, sig, atr, blk, 12.0, FinexBrokerProfile(), RiskConfig())
    assert res.stopped_out is True
    assert res.min_lot_override_count >= 1
    assert res.final_equity >= 0.0


def test_daily_profit_cap_blocks_and_resets_next_day():
    df = _make_bars([
        ("2026-10-01 10:00", 2600, 2601, 2599, 2600),
        ("2026-10-01 10:15", 2600, 2620, 2599.9, 2619),  # huge win > +15% on $100
        ("2026-10-01 10:30", 2619, 2620, 2618, 2619),    # same day -> must be blocked
        ("2026-10-01 10:45", 2619, 2620, 2618, 2619),
        ("2026-10-02 10:00", 2619, 2620, 2618, 2619),    # next day -> allowed again
        ("2026-10-02 10:15", 2619, 2625, 2618.9, 2624),
    ])
    sig = pd.Series([1, 0, 1, 0, 1, 0], index=df.index)
    atr = pd.Series([2.0] * 6, index=df.index)
    blk = pd.Series([False] * 6, index=df.index)
    res = simulate_strategy(
        df,
        sig,
        atr,
        blk,
        100.0,
        FinexBrokerProfile(typical_spread_usd=0.0, slippage_usd=0.0),
        RiskConfig(risk_per_trade_pct=0.10),
    )
    assert res.blocked_by_cap_count >= 1
    assert len(res.trades) == 2


def test_daily_loss_limit_halts_on_floating_drawdown():
    df = _make_bars([
        ("2026-10-01 10:00", 2600, 2601, 2599, 2600),
        ("2026-10-01 10:15", 2600, 2600.5, 2593.0, 2594.0),  # floating loss > -5% on $1000 with 0.1 lot
        ("2026-10-01 10:30", 2594, 2595, 2593, 2594),
    ])
    sig = pd.Series([1, 0, 1], index=df.index)
    atr = pd.Series([10.0, 10.0, 10.0], index=df.index)  # wide SL so floating limit triggers first
    blk = pd.Series([False] * 3, index=df.index)
    res = simulate_strategy(
        df,
        sig,
        atr,
        blk,
        1000.0,
        FinexBrokerProfile(typical_spread_usd=0.0, slippage_usd=0.0),
        RiskConfig(risk_per_trade_pct=0.10),
    )
    assert res.blocked_by_loss_count >= 1
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "daily_loss"


def test_backtester_enforces_session_blackout_and_metrics():
    df = _make_bars([
        ("2026-10-01 05:00", 2600, 2601, 2599, 2600),  # outside session (07-20)
        ("2026-10-01 05:15", 2600, 2610, 2599, 2608),  # blocked by session
        ("2026-10-01 10:00", 2600, 2601, 2599, 2600),  # valid signal
        ("2026-10-01 10:15", 2600, 2601, 2599, 2600),  # blocked by blackout_mask
        ("2026-10-01 11:00", 2600, 2601, 2599, 2600),  # valid short signal
        ("2026-10-01 11:15", 2600, 2600.2, 2595.0, 2596.0),  # short TP hit
    ])
    sig = pd.Series([1, 0, 1, 0, -1, 0], index=df.index)
    atr = pd.Series([2.0] * 6, index=df.index)
    blk = pd.Series([False, False, False, True, False, False], index=df.index)
    res = simulate_strategy(
        df,
        sig,
        atr,
        blk,
        1000.0,
        FinexBrokerProfile(typical_spread_usd=0.0, slippage_usd=0.0),
        RiskConfig(),
    )
    assert len(res.trades) == 1
    assert res.trades[0].side == -1
    assert res.trades[0].exit_reason == "tp"
    assert res.trades[0].pnl_usd > 0

    metrics = compute_metrics(res)
    assert metrics["trade_count"] == 1.0
    assert metrics["win_rate"] == 1.0
    assert metrics["net_return_pct"] > 0.0
    assert metrics["expectancy_usd"] == pytest.approx(res.trades[0].pnl_usd)
    assert metrics["stopped_out"] == 0.0
    assert metrics["min_lot_override_count"] == 0.0


def test_backtester_timeout_insufficient_margin_and_spread_gate():
    # $2 account cannot afford 0.01 lot margin (~$5.20 at 2600 / 500x)
    df = _make_bars([
        ("2026-10-01 10:00", 2600, 2601, 2599, 2600),
        ("2026-10-01 10:15", 2600, 2601, 2599, 2600),
        ("2026-10-01 10:30", 2600, 2601, 2599, 2600),
    ])
    sig = pd.Series([1, 0, 0], index=df.index)
    atr = pd.Series([2.0, 2.0, 2.0], index=df.index)
    blk = pd.Series([False, False, False], index=df.index)
    res_poor = simulate_strategy(df, sig, atr, blk, 2.0, FinexBrokerProfile(), RiskConfig())
    assert len(res_poor.trades) == 0
    assert res_poor.min_lot_override_count == 0

    # Timeout exit after max_holding_bars=2
    res_timeout = simulate_strategy(
        df,
        sig,
        atr,
        blk,
        1000.0,
        FinexBrokerProfile(typical_spread_usd=0.0, slippage_usd=0.0),
        RiskConfig(),
        max_holding_bars=2,
    )
    assert len(res_timeout.trades) == 1
    assert res_timeout.trades[0].exit_reason == "timeout"

    # Max spread gate blocks entry when typical_spread_usd > max_spread_usd
    res_spread = simulate_strategy(
        df,
        sig,
        atr,
        blk,
        1000.0,
        FinexBrokerProfile(typical_spread_usd=1.0),
        RiskConfig(max_spread_usd=0.80),
    )
    assert len(res_spread.trades) == 0


def test_backtester_round_trip_spread_symmetry_and_validation():
    # Flat market timeout: entry at 2600 + 0.125 = 2600.125, exit at 2600 - 0.125 = 2599.875
    # Round-trip spread cost = 0.25 * 0.10 * 100 = $2.50, plus $0.70 commission = -$3.20 PnL
    df = _make_bars([
        ("2026-10-01 10:00", 2600, 2600.1, 2599.9, 2600),
        ("2026-10-01 10:15", 2600, 2600.1, 2599.9, 2600),
    ])
    sig = pd.Series([1, 0], index=df.index)
    atr = pd.Series([10.0, 10.0], index=df.index)
    blk = pd.Series([False, False], index=df.index)
    broker = FinexBrokerProfile(typical_spread_usd=0.25, slippage_usd=0.0, commission_per_lot_usd=7.0)
    res = simulate_strategy(
        df,
        sig,
        atr,
        blk,
        1000.0,
        broker,
        RiskConfig(risk_per_trade_pct=0.10),
        max_holding_bars=1,
    )
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.exit_reason == "timeout"
    assert trade.entry_price == pytest.approx(2600.125)
    assert trade.exit_price == pytest.approx(2599.875)
    assert trade.pnl_usd == pytest.approx(-3.20)

    # Limit TP pays closing half_spread without extra slippage
    df_tp = _make_bars([
        ("2026-10-01 10:00", 2600, 2600.1, 2599.9, 2600),
        ("2026-10-01 10:15", 2600, 2605.0, 2599.9, 2604),
    ])
    broker_slip = FinexBrokerProfile(typical_spread_usd=0.20, slippage_usd=0.05, commission_per_lot_usd=0.0)
    res_tp = simulate_strategy(
        df_tp,
        sig,
        pd.Series([1.0, 1.0], index=df_tp.index),
        blk,
        1000.0,
        broker_slip,
        RiskConfig(),
        tp_atr_mult=2.0,
        sl_atr_mult=1.0,
    )
    assert res_tp.trades[0].exit_reason == "tp"
    assert res_tp.trades[0].entry_price == pytest.approx(2600.15)
    assert res_tp.trades[0].exit_price == pytest.approx(2602.15 - 0.10)

    with pytest.raises(ValueError, match="tp_atr_mult"):
        simulate_strategy(df, sig, atr, blk, 1000.0, broker, RiskConfig(), tp_atr_mult=0.0)
    with pytest.raises(ValueError, match="sl_atr_mult"):
        simulate_strategy(df, sig, atr, blk, 1000.0, broker, RiskConfig(), sl_atr_mult=-1.0)

