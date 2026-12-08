# Phase 1: XAU/USD AI Research & Validation Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an anti-leakage Python exploration and validation lab for XAU/USD that compares rule-based baselines and ML models (LightGBM, XGBoost, Meta-Labeling) under realistic Finex MT5 costs and dual-balance simulations ($12 vs $1,000 benchmark), outputting a Go/No-Go scorecard before Stage 2 MT5 Demo automation.

**Architecture:** Modular Python package `src/xauusd_lab/` organized by responsibility: broker/risk configuration, causal MT5/yfinance data ingestion, USD high-impact news blackout calendar, stationary multi-family feature engineering, Triple-Barrier labeling, realistic Finex bar-by-bar backtester with deterministic Risk Gate, walk-forward ML model arena, and locked-vault experiment runner. Developed with strict TDD (`pytest`) and frequent commits.

**Tech Stack:** Python 3.12 (via Homebrew `python@3.12` venv for reliable scientific wheels), `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `yfinance`, `pyarrow`, `pytest`.

**Spec:** [2026-12-08-xauusd-ai-trading-design.md](file:///Users/rayhanagungmaulana/Documents/my-project/ai-trading/docs/superpowers/specs/2026-12-08-xauusd-ai-trading-design.md)

## Global Constraints

- **Broker (Finex Regular MT5):** `contract_size=100.0` troy oz, `min_lot=0.01`, `max_leverage=500`, no Cent account; costs (spread, commission, swap, stop-out) must be configurable via `FinexBrokerProfile`.
- **Risk Gate:** Daily Profit Cap `+15%` (realized PnL, ceiling not quota; resets next server day), Daily Loss Limit `-5%` (realized + floating equity kill switch), target risk `0.5%–1.0%` per trade with server-side ATR SL/TP, max `1` open position, London+NY active session, rollover & ±30 min CPI/NFP/FOMC blackout.
- **Validation:** `75%` Walk-Forward Development (`TimeSeriesSplit` with `gap >= max_holding_bars`, all scalers inside `sklearn.pipeline.Pipeline`) + `25%` Locked Out-of-Sample Vault (evaluated once at the end).
- **Go/No-Go Gate:** OOS Profit Factor >= `1.25` after costs, positive expectancy in >= `60%` of walk-forward folds, Max Drawdown <= `15%` on benchmark equity, >= `50` OOS trades.
- **Operating Cost:** `$0` (no paid LLM or data APIs).
- **Scope Boundary:** Phase 1 only; Phase 2 (`FinexBridgeEA.mq5` + FastAPI) gets a separate plan after Phase 1 passes Go/No-Go.

## Review Focus

- **Higher-timeframe look-ahead bias:** Unclosed `H1`/`H4` bars leaking into `M15` rows -> pinned to Task 2 (`test_align_higher_timeframe_is_strictly_causal`).
- **Same-bar TP & SL collision:** Volatile XAU/USD candles hitting both TP and SL within one bar must conservatively resolve as SL-hit-first -> pinned to Task 4 (`test_triple_barrier_tie_breaks_conservatively_to_sl`) & Task 5 (`test_backtester_resolves_same_bar_tp_sl_as_sl`).
- **Minimum-lot `$12` stop-out & override:** `0.01` lot XAU/USD on a `$12` balance consumes ~$5–$6 margin and risks >5% per SL; must log `min_lot_override_count` and trigger `stopped_out=True` cleanly without negative equity -> pinned to Task 5 (`test_twelve_dollar_account_triggers_stop_out_and_logs_override`).
- **Daily Profit Cap vs Daily Loss Limit semantics:** `+15%` realized PnL blocks new entries only and resets next server day, whereas `-5%` floating+realized equity force-closes active trades and halts the day -> pinned to Task 5 (`test_daily_profit_cap_blocks_and_resets_next_day`, `test_daily_loss_limit_halts_on_floating_drawdown`).
- **Walk-forward leakage & No-Go enforcement:** Overlapping label horizons must be purged by `gap >= max_holding_bars`, and if no candidate passes Go/No-Go, no winning model artifact may be saved -> pinned to Task 6 (`test_walk_forward_enforces_gap_and_no_future_leakage`) & Task 7 (`test_phase1_lab_reports_nogo_when_no_candidate_passes`).

---

### Task 1: Project Scaffolding, Python 3.12 Environment, & Config Dataclasses

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/xauusd_lab/__init__.py`
- Create: `src/xauusd_lab/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: None
- Produces:
  - `FinexBrokerProfile(symbol: str = "XAUUSD", contract_size: float = 100.0, min_lot: float = 0.01, lot_step: float = 0.01, max_leverage: int = 500, typical_spread_usd: float = 0.35, rollover_spread_usd: float = 1.20, commission_per_lot_usd: float = 0.0, slippage_usd: float = 0.10, stop_out_margin_pct: float = 20.0, server_utc_offset_hours: int = 2)`
  - `RiskConfig(daily_profit_cap_pct: float = 0.15, daily_loss_limit_pct: float = -0.05, risk_per_trade_pct: float = 0.01, max_open_positions: int = 1, max_spread_usd: float = 0.80, session_start_utc: int = 7, session_end_utc: int = 20, rollover_start_utc: int = 21, rollover_end_utc: int = 22, news_blackout_minutes: int = 30)`
  - `GoNoGoCriteria(min_oos_profit_factor: float = 1.25, min_positive_fold_ratio: float = 0.60, max_benchmark_drawdown_pct: float = 0.15, min_oos_trades: int = 50)`
  - `load_broker_profile(path: Path | None = None) -> FinexBrokerProfile`

- [ ] **Step 1: Initialize git repo, Python 3.12 venv, `.gitignore`, and `pyproject.toml`**

Check Python 3.12 (`brew install python@3.12` if missing), create `.venv` with `python3.12 -m venv .venv`, install editable package + deps (`pandas numpy scikit-learn lightgbm xgboost yfinance pyarrow pytest`), and add `.gitignore` (ignoring `.venv/`, `__pycache__/`, `*.parquet`, `artifacts/`, `.DS_Store`).

- [ ] **Step 2: Write the failing test in `tests/test_config.py`**

```python
from pathlib import Path
from xauusd_lab.config import FinexBrokerProfile, GoNoGoCriteria, RiskConfig, load_broker_profile

def test_default_finex_and_risk_constraints():
    broker = FinexBrokerProfile()
    risk = RiskConfig()
    criteria = GoNoGoCriteria()
    assert broker.contract_size == 100.0
    assert broker.min_lot == 0.01
    assert broker.max_leverage == 500
    assert risk.daily_profit_cap_pct == 0.15
    assert risk.daily_loss_limit_pct == -0.05
    assert risk.max_open_positions == 1
    assert criteria.min_oos_profit_factor == 1.25
    assert criteria.min_oos_trades == 50

def test_load_broker_profile_overrides_from_json(tmp_path: Path):
    cfg = tmp_path / "finex.json"
    cfg.write_text('{"typical_spread_usd": 0.45, "commission_per_lot_usd": 3.0}')
    profile = load_broker_profile(cfg)
    assert profile.typical_spread_usd == 0.45
    assert profile.commission_per_lot_usd == 3.0
    assert profile.contract_size == 100.0
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'xauusd_lab'`

- [ ] **Step 4: Implement `src/xauusd_lab/__init__.py` and `src/xauusd_lab/config.py`**

Define frozen dataclasses `FinexBrokerProfile`, `RiskConfig`, `GoNoGoCriteria` and `load_broker_profile(path: Path | None = None) -> FinexBrokerProfile` reading optional JSON overrides.

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: PASS (2 passed)
```bash
git init && git add .gitignore pyproject.toml src/xauusd_lab/__init__.py src/xauusd_lab/config.py tests/test_config.py
git commit -m "chore: scaffold xauusd_lab package and Finex/risk config dataclasses"
```

---

### Task 2: MT5 CSV / yfinance Data Loader & Causal Multi-Timeframe Aligner

**Files:**
- Create: `src/xauusd_lab/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `FinexBrokerProfile` (from `config.py`)
- Produces:
  - `load_mt5_csv(path: Path, server_utc_offset_hours: int = 2) -> pd.DataFrame` (returns UTC-indexed DataFrame with lowercase columns `["open", "high", "low", "close", "volume"]` sorted ascending, deduplicated)
  - `fetch_yfinance_fallback(symbol: str = "GC=F", period: str = "60d", interval: str = "15m") -> pd.DataFrame`
  - `align_higher_timeframe(base_df: pd.DataFrame, higher_df: pd.DataFrame, prefix: str) -> pd.DataFrame` (shifts `higher_df` by 1 closed bar and forward-fills onto `base_df.index` via `merge_asof(..., direction="backward")`)

- [ ] **Step 1: Write the failing tests in `tests/test_data.py`**

```python
import pandas as pd
from pathlib import Path
from xauusd_lab.data import align_higher_timeframe, load_mt5_csv

def test_load_mt5_csv_parses_tab_or_comma_and_converts_to_utc(tmp_path: Path):
    csv_path = tmp_path / "XAUUSD_M15.csv"
    csv_path.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2026.10.01\t10:00:00\t2650.0\t2652.0\t2649.0\t2651.0\t120\t0\t35\n"
        "2026.10.01\t10:15:00\t2651.0\t2653.0\t2650.5\t2652.5\t140\t0\t35\n"
    )
    df = load_mt5_csv(csv_path, server_utc_offset_hours=2)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.tz is not None
    assert df.index[0] == pd.Timestamp("2026-10-01 08:00:00", tz="UTC")

def test_align_higher_timeframe_is_strictly_causal():
    idx_m15 = pd.date_range("2026-10-01 08:00", periods=8, freq="15min", tz="UTC")
    base = pd.DataFrame({"close": range(8)}, index=idx_m15)
    idx_h1 = pd.date_range("2026-10-01 08:00", periods=2, freq="1h", tz="UTC")
    higher = pd.DataFrame({"close": [100.0, 200.0]}, index=idx_h1)
    aligned = align_higher_timeframe(base, higher, prefix="h1")
    # During 08:00-08:45, 08:00 H1 bar is NOT closed yet -> must be NaN; at 09:00 it sees 08:00's 100.0
    assert aligned.loc["2026-10-01 08:45:00+00:00", "h1_close"] != aligned.loc["2026-10-01 08:45:00+00:00", "h1_close"]  # NaN
    assert aligned.loc["2026-10-01 09:00:00+00:00", "h1_close"] == 100.0
    assert aligned.loc["2026-10-01 09:45:00+00:00", "h1_close"] == 100.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'xauusd_lab.data'`

- [ ] **Step 3: Implement `load_mt5_csv`, `fetch_yfinance_fallback`, and `align_higher_timeframe` in `src/xauusd_lab/data.py`**

Support both MT5 tab-separated (`<DATE>\t<TIME>...`) and standard comma-separated OHLCV CSVs; normalize timestamps to UTC; implement `align_higher_timeframe` by shifting `higher_df` by 1 bar (`shift(1)`) before `pd.merge_asof(..., direction="backward")`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `.venv/bin/pytest tests/test_data.py -v`
Expected: PASS (2 passed)
```bash
git add src/xauusd_lab/data.py tests/test_data.py
git commit -m "feat: add MT5 CSV / yfinance loader and causal multi-timeframe aligner"
```

---

### Task 3: High-Impact USD News & Rollover Blackout Calendar

**Files:**
- Create: `data/usd_high_impact_calendar.json`
- Create: `src/xauusd_lab/news_calendar.py`
- Test: `tests/test_news_calendar.py`

**Interfaces:**
- Consumes: `RiskConfig` (from `config.py`)
- Produces:
  - `load_news_events(path: Path) -> pd.DatetimeIndex` (UTC timestamps of USD CPI, NFP, FOMC releases)
  - `build_blackout_mask(index: pd.DatetimeIndex, events: pd.DatetimeIndex, window_minutes: int = 30, rollover_start_utc: int = 21, rollover_end_utc: int = 22) -> pd.Series` (boolean Series indexed by `index`, `True` where new entries are blocked)

- [ ] **Step 1: Write the failing test in `tests/test_news_calendar.py`**

```python
import pandas as pd
from pathlib import Path
from xauusd_lab.news_calendar import build_blackout_mask, load_news_events

def test_blackout_mask_blocks_news_window_and_rollover(tmp_path: Path):
    cal = tmp_path / "cal.json"
    cal.write_text('{"events": [{"name": "NFP", "utc": "2026-10-02T12:30:00Z"}]}')
    events = load_news_events(cal)
    idx = pd.DatetimeIndex([
        "2026-10-02T11:45:00Z",  # allowed
        "2026-10-02T12:15:00Z",  # within -30m of NFP -> blocked
        "2026-10-02T12:45:00Z",  # within +30m of NFP -> blocked
        "2026-10-02T13:15:00Z",  # allowed
        "2026-10-02T21:15:00Z",  # rollover -> blocked
    ])
    mask = build_blackout_mask(idx, events, window_minutes=30, rollover_start_utc=21, rollover_end_utc=22)
    assert mask.tolist() == [False, True, True, False, True]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_news_calendar.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'xauusd_lab.news_calendar'`

- [ ] **Step 3: Create `data/usd_high_impact_calendar.json` (curated 2024–2026 CPI/NFP/FOMC UTC timestamps) and implement `src/xauusd_lab/news_calendar.py`**

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `.venv/bin/pytest tests/test_news_calendar.py -v`
Expected: PASS (1 passed)
```bash
git add data/usd_high_impact_calendar.json src/xauusd_lab/news_calendar.py tests/test_news_calendar.py
git commit -m "feat: add zero-cost USD CPI/NFP/FOMC and rollover blackout calendar"
```

---

### Task 4: Stationary Multi-Family Feature Engine & Triple-Barrier Labeler

**Files:**
- Create: `src/xauusd_lab/features.py`
- Create: `src/xauusd_lab/labeling.py`
- Test: `tests/test_features.py`
- Test: `tests/test_labeling.py`

**Interfaces:**
- Consumes: `align_higher_timeframe` (from `data.py`)
- Produces:
  - `build_features(df_m15: pd.DataFrame, df_h1: pd.DataFrame | None = None, df_h4: pd.DataFrame | None = None) -> pd.DataFrame` (stationary features across trend, momentum, volatility/candle structure, cyclical session time + raw `atr_14` column for barrier/SL sizing; no NaNs after warmup drop, no infs)
  - `compute_triple_barrier_labels(df: pd.DataFrame, atr_col: str = "atr_14", tp_mult: float = 2.0, sl_mult: float = 1.0, max_holding_bars: int = 24) -> pd.DataFrame` (returns columns `["label", "exit_bar_idx", "barrier_hit"]` where `label` is `1` for TP hit first, `0` for SL/timeout; conservative tie-break when TP & SL touch on same bar -> `0` / SL first)

- [ ] **Step 1: Write the failing tests in `tests/test_features.py` and `tests/test_labeling.py`**

```python
# tests/test_features.py
import numpy as np
import pandas as pd
from xauusd_lab.features import build_features

def test_build_features_is_causal_and_stationary():
    idx = pd.date_range("2026-10-01 00:00", periods=120, freq="15min", tz="UTC")
    rng = np.random.default_rng(7)
    close = 2600.0 + np.cumsum(rng.normal(0, 1.5, len(idx)))
    df = pd.DataFrame({
        "open": close - 0.5, "high": close + 1.5, "low": close - 1.5,
        "close": close, "volume": rng.integers(50, 200, len(idx)),
    }, index=idx)
    feats_a = build_features(df)
    df_perturbed = df.copy()
    df_perturbed.iloc[-1, df_perturbed.columns.get_loc("close")] += 500.0
    df_perturbed.iloc[-1, df_perturbed.columns.get_loc("high")] += 500.0
    feats_b = build_features(df_perturbed)
    assert "atr_14" in feats_a.columns
    assert not feats_a.isna().any().any()
    pd.testing.assert_frame_equal(feats_a.iloc[:-1], feats_b.iloc[:-1])
```

```python
# tests/test_labeling.py
import pandas as pd
from xauusd_lab.labeling import compute_triple_barrier_labels

def test_triple_barrier_tie_breaks_conservatively_to_sl():
    idx = pd.date_range("2026-10-01 08:00", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "open":  [2600.0, 2600.0, 2600.0, 2600.0],
        "high":  [2601.0, 2610.0, 2601.0, 2601.0],  # bar 1 hits BOTH TP (+4) and SL (-2)
        "low":   [2599.0, 2595.0, 2599.0, 2599.0],
        "close": [2600.0, 2605.0, 2600.0, 2600.0],
        "atr_14": [2.0, 2.0, 2.0, 2.0],
    }, index=idx)
    labels = compute_triple_barrier_labels(df, tp_mult=2.0, sl_mult=1.0, max_holding_bars=2)
    assert labels.iloc[0]["label"] == 0
    assert labels.iloc[0]["barrier_hit"] == "sl"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_features.py tests/test_labeling.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/xauusd_lab/features.py` and `src/xauusd_lab/labeling.py`**

Implement stationary multi-family features (EMA/SMA ratios, ADX, Donchian pos, RSI, MACD norm, ROC, ATR%, Bollinger width/z-score, candle body/wick ratios, London/NY session flags & sin/cos hour) and causal Triple-Barrier labeling (evaluating entry at next bar open or current close with strictly future `i+1..i+max_holding_bars` high/low checks and conservative SL-first tie-breaking).

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `.venv/bin/pytest tests/test_features.py tests/test_labeling.py -v`
Expected: PASS (2 passed)
```bash
git add src/xauusd_lab/features.py src/xauusd_lab/labeling.py tests/test_features.py tests/test_labeling.py
git commit -m "feat: add causal multi-family feature engine and triple-barrier labeler"
```

---

### Task 5: Realistic Finex XAU/USD Backtester with Deterministic Risk Gate

**Files:**
- Create: `src/xauusd_lab/backtester.py`
- Test: `tests/test_backtester.py`

**Interfaces:**
- Consumes: `FinexBrokerProfile`, `RiskConfig` (from `config.py`)
- Produces:
  - `TradeRecord` dataclass (`entry_time`, `exit_time`, `side`, `lots`, `entry_price`, `exit_price`, `pnl_usd`, `exit_reason`, `min_lot_override`)
  - `BacktestResult` dataclass (`initial_balance`, `final_equity`, `equity_curve`, `trades`, `stopped_out`, `min_lot_override_count`, `blocked_by_cap_count`, `blocked_by_loss_count`)
  - `simulate_strategy(df: pd.DataFrame, signals: pd.Series, atr: pd.Series, blackout_mask: pd.Series, initial_balance: float, broker: FinexBrokerProfile, risk: RiskConfig, tp_atr_mult: float = 2.0, sl_atr_mult: float = 1.0, max_holding_bars: int = 24) -> BacktestResult`
  - `compute_metrics(result: BacktestResult) -> dict[str, float]` (`net_return_pct`, `profit_factor`, `max_drawdown_pct`, `win_rate`, `trade_count`, `expectancy_usd`, `stopped_out`, `min_lot_override_count`)

- [ ] **Step 1: Write the failing tests in `tests/test_backtester.py`**

```python
import pandas as pd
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
    atr = pd.Series([2.0]*6, index=df.index)
    blk = pd.Series([False]*6, index=df.index)
    res = simulate_strategy(df, sig, atr, blk, 100.0, FinexBrokerProfile(typical_spread_usd=0.0, slippage_usd=0.0), RiskConfig(risk_per_trade_pct=0.10))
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
    blk = pd.Series([False]*3, index=df.index)
    res = simulate_strategy(df, sig, atr, blk, 1000.0, FinexBrokerProfile(typical_spread_usd=0.0, slippage_usd=0.0), RiskConfig(risk_per_trade_pct=0.10))
    assert res.blocked_by_loss_count >= 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_backtester.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'xauusd_lab.backtester'`

- [ ] **Step 3: Implement `src/xauusd_lab/backtester.py`**

Simulate bar-by-bar execution: signal on bar `t` executes at bar `t+1` open + half-spread + slippage; enforce session window (`session_start_utc <= hour < session_end_utc`), `blackout_mask`, `max_open_positions=1`, Finex margin check, `min_lot=0.01` override logging, stop-out check, realized `+15%` Daily Profit Cap (resets on new server day), and floating+realized `-5%` Daily Loss Limit kill switch.

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `.venv/bin/pytest tests/test_backtester.py -v`
Expected: PASS (4 passed)
```bash
git add src/xauusd_lab/backtester.py tests/test_backtester.py
git commit -m "feat: add realistic Finex XAU/USD backtester with deterministic risk gate"
```

---

### Task 6: Strategy Arena & Anti-Leakage Walk-Forward Evaluator

**Files:**
- Create: `src/xauusd_lab/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: `build_features` (`features.py`), `compute_triple_barrier_labels` (`labeling.py`), `simulate_strategy` & `compute_metrics` (`backtester.py`), `FinexBrokerProfile` & `RiskConfig` (`config.py`)
- Produces:
  - `CandidateStrategy` protocol (`name: str`, `fit(X_train, y_train, sample_weight=None)`, `predict_signals(X) -> pd.Series`)
  - `BaselineTrendStrategy`, `BaselineMeanReversionStrategy`, `LightGBMStrategy`, `XGBoostStrategy`, `MetaLabelingStrategy` (ML strategies wrap `StandardScaler` inside `sklearn.pipeline.Pipeline` where needed)
  - `WalkForwardResult` dataclass (`strategy_name`, `fold_metrics`, `fold_expectancies`, `oos_signals`)
  - `run_walk_forward_cv(strategy_factory, df_m15, X, labels_df, blackout_mask, broker, risk, n_splits: int = 5, max_holding_bars: int = 24) -> WalkForwardResult`

- [ ] **Step 1: Write the failing test in `tests/test_models.py`**

```python
import numpy as np
import pandas as pd
from xauusd_lab.config import FinexBrokerProfile, RiskConfig
from xauusd_lab.features import build_features
from xauusd_lab.labeling import compute_triple_barrier_labels
from xauusd_lab.models import BaselineTrendStrategy, LightGBMStrategy, run_walk_forward_cv

def test_walk_forward_enforces_gap_and_no_future_leakage():
    idx = pd.date_range("2026-09-01 00:00", periods=450, freq="15min", tz="UTC")
    rng = np.random.default_rng(42)
    close = 2600.0 + np.cumsum(rng.normal(0, 1.2, len(idx)))
    df = pd.DataFrame({
        "open": close - 0.3, "high": close + 1.5, "low": close - 1.5,
        "close": close, "volume": rng.integers(50, 300, len(idx)),
    }, index=idx)
    X = build_features(df)
    aligned_df = df.loc[X.index].copy()
    aligned_df["atr_14"] = X["atr_14"]
    labels = compute_triple_barrier_labels(aligned_df, max_holding_bars=12)
    blk = pd.Series(False, index=X.index)

    wf_trend = run_walk_forward_cv(BaselineTrendStrategy, aligned_df, X, labels, blk, FinexBrokerProfile(), RiskConfig(), n_splits=4, max_holding_bars=12)
    wf_lgb = run_walk_forward_cv(LightGBMStrategy, aligned_df, X, labels, blk, FinexBrokerProfile(), RiskConfig(), n_splits=4, max_holding_bars=12)
    assert len(wf_trend.fold_metrics) == 4
    assert len(wf_lgb.fold_metrics) == 4
    assert wf_lgb.oos_signals.index.isin(X.index).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'xauusd_lab.models'`

- [ ] **Step 3: Implement `src/xauusd_lab/models.py`**

Implement all 5 candidate strategies (`BaselineTrendStrategy`, `BaselineMeanReversionStrategy`, `LightGBMStrategy`, `XGBoostStrategy`, `MetaLabelingStrategy`) and `run_walk_forward_cv` using `TimeSeriesSplit(n_splits=n_splits, gap=max_holding_bars)`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `.venv/bin/pytest tests/test_models.py -v`
Expected: PASS (1 passed)
```bash
git add src/xauusd_lab/models.py tests/test_models.py
git commit -m "feat: add 5-candidate strategy arena and purged walk-forward evaluator"
```

---

### Task 7: Locked-Vault Phase 1 Experiment Runner & Go/No-Go Scorecard CLI

**Files:**
- Create: `src/xauusd_lab/experiment.py`
- Create: `scripts/run_phase1.py`
- Test: `tests/test_experiment.py`

**Interfaces:**
- Consumes: `load_mt5_csv`, `fetch_yfinance_fallback` (`data.py`), `load_news_events`, `build_blackout_mask` (`news_calendar.py`), `build_features` (`features.py`), `compute_triple_barrier_labels` (`labeling.py`), `simulate_strategy`, `compute_metrics` (`backtester.py`), `run_walk_forward_cv` (`models.py`), `GoNoGoCriteria` (`config.py`)
- Produces:
  - `evaluate_go_nogo(oos_metrics: dict[str, float], fold_expectancies: list[float], criteria: GoNoGoCriteria) -> tuple[bool, list[str]]`
  - `run_phase1_lab(df_m15: pd.DataFrame, df_h1: pd.DataFrame | None = None, df_h4: pd.DataFrame | None = None, output_dir: Path = Path("artifacts/phase1"), broker: FinexBrokerProfile | None = None, risk: RiskConfig | None = None, criteria: GoNoGoCriteria | None = None) -> Path` (splits 75% dev / 25% locked vault, evaluates all 5 candidates on both `$1,000` benchmark and `$12` survival mode, writes `scorecard.md` and `scorecard.json`, saves model artifact ONLY if Go/No-Go passes)

- [ ] **Step 1: Write the failing test in `tests/test_experiment.py`**

```python
import numpy as np
import pandas as pd
from pathlib import Path
from xauusd_lab.config import GoNoGoCriteria
from xauusd_lab.experiment import evaluate_go_nogo, run_phase1_lab

def test_evaluate_go_nogo_enforces_all_four_gates():
    crit = GoNoGoCriteria()
    ok, reasons = evaluate_go_nogo(
        {"profit_factor": 1.35, "max_drawdown_pct": 0.10, "trade_count": 60},
        [2.0, 1.5, -0.5, 3.0, 1.0],
        crit,
    )
    assert ok is True
    assert reasons == []

    fail, fail_reasons = evaluate_go_nogo(
        {"profit_factor": 1.10, "max_drawdown_pct": 0.22, "trade_count": 20},
        [-1.0, -2.0, 1.0],
        crit,
    )
    assert fail is False
    assert len(fail_reasons) == 4

def test_phase1_lab_reports_nogo_when_no_candidate_passes(tmp_path: Path):
    idx = pd.date_range("2026-08-01 00:00", periods=600, freq="15min", tz="UTC")
    rng = np.random.default_rng(99)
    close = 2600.0 + np.cumsum(rng.normal(0, 0.8, len(idx)))
    df = pd.DataFrame({
        "open": close - 0.2, "high": close + 1.0, "low": close - 1.0,
        "close": close, "volume": rng.integers(50, 200, len(idx)),
    }, index=idx)
    report_path = run_phase1_lab(df, output_dir=tmp_path)
    assert report_path.exists()
    text = report_path.read_text()
    assert "NO-GO" in text
    assert "$12" in text
    assert not (tmp_path / "winner_model.pkl").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_experiment.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'xauusd_lab.experiment'`

- [ ] **Step 3: Implement `src/xauusd_lab/experiment.py` and `scripts/run_phase1.py`**

Implement `evaluate_go_nogo`, `run_phase1_lab`, and CLI `scripts/run_phase1.py` accepting `--m15-csv`, `--h1-csv`, `--h4-csv`, `--broker-json`, or `--yfinance-fallback`.

- [ ] **Step 4: Run full test suite to verify everything passes and commit**

Run: `.venv/bin/pytest -v`
Expected: ALL PASS
```bash
git add src/xauusd_lab/experiment.py scripts/run_phase1.py tests/test_experiment.py
git commit -m "feat: add locked-vault Phase 1 experiment runner and Go/No-Go scorecard CLI"
```
