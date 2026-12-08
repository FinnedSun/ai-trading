"""Locked-vault Phase 1 experiment runner and Go/No-Go scorecard."""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from xauusd_lab.backtester import BacktestResult, compute_metrics, simulate_strategy
from xauusd_lab.config import FinexBrokerProfile, GoNoGoCriteria, RiskConfig
from xauusd_lab.features import build_features
from xauusd_lab.labeling import compute_triple_barrier_labels
from xauusd_lab.models import (
    BaselineMeanReversionStrategy,
    BaselineTrendStrategy,
    CandidateStrategy,
    LightGBMStrategy,
    MetaLabelingStrategy,
    XGBoostStrategy,
    _BaseBinaryMLStrategy,
    ev_probability_threshold,
    run_walk_forward_cv,
)
from xauusd_lab.news_calendar import build_blackout_mask, load_news_events

_BENCHMARK_BALANCE_USD = 1000.0
_SURVIVAL_BALANCE_USD = 12.0


def evaluate_go_nogo(
    oos_metrics: dict[str, float],
    fold_expectancies: list[float],
    criteria: GoNoGoCriteria,
) -> tuple[bool, list[str]]:
    """Evaluate all four Go/No-Go gates against OOS metrics and CV fold expectancies."""
    reasons: list[str] = []

    profit_factor = float(oos_metrics.get("profit_factor", 0.0))
    if math.isnan(profit_factor) or profit_factor < criteria.min_oos_profit_factor:
        reasons.append(
            f"OOS profit_factor {profit_factor:.3f} < {criteria.min_oos_profit_factor:.3f}"
        )

    pos_ratio = (
        sum(1 for exp in fold_expectancies if exp > 0.0) / len(fold_expectancies)
        if fold_expectancies
        else 0.0
    )
    if pos_ratio < criteria.min_positive_fold_ratio:
        reasons.append(
            f"Positive fold ratio {pos_ratio:.2%} < {criteria.min_positive_fold_ratio:.2%}"
        )

    max_dd = float(oos_metrics.get("max_drawdown_pct", 1.0))
    if not math.isfinite(max_dd) or max_dd > criteria.max_benchmark_drawdown_pct:
        reasons.append(
            f"Benchmark max_drawdown_pct {max_dd:.2%} > {criteria.max_benchmark_drawdown_pct:.2%}"
        )

    trade_count = int(oos_metrics.get("trade_count", 0))
    if trade_count < criteria.min_oos_trades:
        reasons.append(f"OOS trade_count {trade_count} < {criteria.min_oos_trades}")

    return (len(reasons) == 0, reasons)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy scalars and non-finite floats for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _format_pf(val: float) -> str:
    if math.isinf(val):
        return "inf"
    if math.isnan(val):
        return "nan"
    return f"{val:.2f}"


def _build_candidate_record(
    name: str,
    passed: bool,
    fail_reasons: list[str],
    fold_expectancies: list[float],
    bt_1000: BacktestResult,
    metrics_1000: dict[str, float],
    bt_12: BacktestResult,
    metrics_12: dict[str, float],
) -> dict[str, Any]:
    pos_ratio = (
        sum(1 for exp in fold_expectancies if exp > 0.0) / len(fold_expectancies)
        if fold_expectancies
        else 0.0
    )
    return {
        "name": name,
        "passed": passed,
        "fail_reasons": fail_reasons,
        "positive_fold_ratio": pos_ratio,
        "fold_expectancies": [float(x) for x in fold_expectancies],
        "benchmark_1000": {
            **metrics_1000,
            "final_equity": float(bt_1000.final_equity),
            "blocked_by_cap_count": int(bt_1000.blocked_by_cap_count),
            "blocked_by_loss_count": int(bt_1000.blocked_by_loss_count),
        },
        "survival_12": {
            **metrics_12,
            "final_equity": float(bt_12.final_equity),
            "survived": not bt_12.stopped_out,
            "stopped_out": bool(bt_12.stopped_out),
            "min_lot_override_count": int(bt_12.min_lot_override_count),
        },
    }


def _render_scorecard_markdown(payload: dict[str, Any]) -> str:
    verdict = payload["verdict"]
    split = payload["split"]
    crit = payload["criteria"]
    candidates = payload["candidates"]

    lines: list[str] = [
        "# Phase 1 XAU/USD Research Lab Scorecard",
        "",
        f"**Verdict:** **{verdict}**",
        "",
        "## Data Split & Purge",
        f"- Total aligned bars: `{split['total_bars']}`",
        f"- Walk-Forward Dev (75%): `{split['dev_bars']}` bars (`{split['dev_start']}` -> `{split['dev_end']}`)",
        f"- Purge gap before vault: `{split['purged_gap_bars']}` bars (`max_holding_bars`)",
        f"- Locked OOS Vault (25%): `{split['vault_bars']}` bars (`{split['vault_start']}` -> `{split['vault_end']}`)",
        "",
        "## Go/No-Go Criteria",
        f"- Min OOS Profit Factor: `{crit['min_oos_profit_factor']:.2f}`",
        f"- Min Positive Fold Ratio: `{crit['min_positive_fold_ratio']:.0%}`",
        f"- Max Benchmark Drawdown: `{crit['max_benchmark_drawdown_pct']:.0%}`",
        f"- Min OOS Trades: `{crit['min_oos_trades']}`",
        "",
        "## $1,000 Benchmark Results (Locked OOS Vault)",
        "",
        "| Strategy | Profit Factor | Net Return | Max DD | Win Rate | Trades | Pos Fold Ratio | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for c in candidates:
        b = c["benchmark_1000"]
        gate = "GO" if c["passed"] else "NO-GO"
        lines.append(
            f"| `{c['name']}` | {_format_pf(b['profit_factor'])} | "
            f"{b['net_return_pct']:.2%} | {b['max_drawdown_pct']:.2%} | "
            f"{b['win_rate']:.2%} | {int(b['trade_count'])} | "
            f"{c['positive_fold_ratio']:.0%} | {gate} |"
        )

    lines.extend(
        [
            "",
            "## $12 Survival Mode Results (Locked OOS Vault)",
            "",
            "| Strategy | Status | Final Equity | Net Return | Max DD | Trades | `min_lot_override_count` |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    for c in candidates:
        s = c["survival_12"]
        status = "STOPPED OUT" if s["stopped_out"] else "SURVIVED"
        lines.append(
            f"| `{c['name']}` | {status} | ${s['final_equity']:.2f} | "
            f"{s['net_return_pct']:.2%} | {s['max_drawdown_pct']:.2%} | "
            f"{int(s['trade_count'])} | {s['min_lot_override_count']} |"
        )

    lines.extend(["", "## Gate Evaluation Details", ""])
    for c in candidates:
        if c["passed"]:
            lines.append(f"- `{c['name']}`: **PASSED** all 4 Go/No-Go gates.")
        else:
            joined = "; ".join(c["fail_reasons"])
            lines.append(f"- `{c['name']}`: **FAILED** ({joined})")

    lines.extend(["", "## Promotion Decision", ""])
    if verdict == "GO" and payload["winner"]:
        lines.append(
            f"- Winner: `{payload['winner']}` saved to `{payload['winner_model_path']}`."
        )
    else:
        lines.append(
            "- Result is **NO-GO**: no candidate passed all 4 Go/No-Go gates. `winner_model.pkl` was NOT saved."
        )
    lines.append("")
    return "\n".join(lines)


def run_phase1_lab(
    df_m15: pd.DataFrame,
    df_h1: pd.DataFrame | None = None,
    df_h4: pd.DataFrame | None = None,
    output_dir: Path = Path("artifacts/phase1"),
    broker: FinexBrokerProfile | None = None,
    risk: RiskConfig | None = None,
    criteria: GoNoGoCriteria | None = None,
    max_holding_bars: int = 24,
    n_splits: int = 5,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.0,
    prob_threshold: float | None = None,
) -> Path:
    """Run 75% walk-forward dev / 25% locked-vault OOS evaluation and write scorecards."""
    broker_cfg = broker if broker is not None else FinexBrokerProfile()
    risk_cfg = risk if risk is not None else RiskConfig()
    criteria_cfg = criteria if criteria is not None else GoNoGoCriteria()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = build_features(df_m15, df_h1=df_h1, df_h4=df_h4)
    if len(X) < 40:
        raise ValueError(f"Insufficient aligned bars after feature engineering: {len(X)}")

    aligned_df = df_m15.loc[X.index].copy()
    aligned_df["atr_14"] = X["atr_14"]

    events = load_news_events()
    blackout_mask = build_blackout_mask(aligned_df.index, events, risk_config=risk_cfg)

    split_idx = int(len(X) * 0.75)
    if split_idx < 3 * (max_holding_bars + 1) or split_idx >= len(X):
        raise ValueError(
            f"Dataset too small ({len(X)} aligned bars) for 75/25 split with gap={max_holding_bars}"
        )

    df_dev = aligned_df.iloc[:split_idx]
    X_dev = X.iloc[:split_idx]
    blk_dev = blackout_mask.iloc[:split_idx]
    labels_dev = compute_triple_barrier_labels(
        df_dev,
        tp_mult=tp_atr_mult,
        sl_mult=sl_atr_mult,
        max_holding_bars=max_holding_bars,
    )

    train_end = split_idx - max_holding_bars
    X_train_final = X_dev.iloc[:train_end]
    y_train_final = labels_dev["label"].iloc[:train_end]

    df_vault = aligned_df.iloc[split_idx:]
    X_vault = X.iloc[split_idx:]
    atr_vault = X_vault["atr_14"]
    blk_vault = blackout_mask.iloc[split_idx:]

    effective_splits = min(n_splits, max(2, (len(X_dev) - max_holding_bars - 1) // 20))
    threshold = (
        float(prob_threshold)
        if prob_threshold is not None
        else ev_probability_threshold(tp_atr_mult, sl_atr_mult)
    )

    def _make_meta_mr() -> MetaLabelingStrategy:
        strat = MetaLabelingStrategy(
            primary=BaselineMeanReversionStrategy(),
            meta_threshold=threshold,
        )
        strat.name = "meta_labeling_mr"
        return strat

    candidate_factories: list[Callable[[], CandidateStrategy]] = [
        BaselineTrendStrategy,
        BaselineMeanReversionStrategy,
        lambda: LightGBMStrategy(prob_threshold=threshold),
        lambda: XGBoostStrategy(prob_threshold=threshold),
        lambda: MetaLabelingStrategy(meta_threshold=threshold),
        _make_meta_mr,
    ]

    candidate_records: list[dict[str, Any]] = []
    passing_candidates: list[tuple[dict[str, Any], CandidateStrategy]] = []

    for factory in candidate_factories:
        wf = run_walk_forward_cv(
            strategy_factory=factory,
            df_m15=df_dev,
            X=X_dev,
            labels_df=labels_dev,
            blackout_mask=blk_dev,
            broker=broker_cfg,
            risk=risk_cfg,
            n_splits=effective_splits,
            max_holding_bars=max_holding_bars,
            initial_balance=_BENCHMARK_BALANCE_USD,
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
        )

        strategy = factory()
        if isinstance(strategy, (_BaseBinaryMLStrategy, MetaLabelingStrategy)):
            strategy.fit(X_train_final, labels_dev.iloc[:train_end])
        else:
            strategy.fit(X_train_final, y_train_final)
        vault_signals = strategy.predict_signals(X_vault).reindex(X_vault.index).fillna(0).astype(int)

        bt_1000 = simulate_strategy(
            df=df_vault,
            signals=vault_signals,
            atr=atr_vault,
            blackout_mask=blk_vault,
            initial_balance=_BENCHMARK_BALANCE_USD,
            broker=broker_cfg,
            risk=risk_cfg,
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
            max_holding_bars=max_holding_bars,
        )
        metrics_1000 = compute_metrics(bt_1000)

        bt_12 = simulate_strategy(
            df=df_vault,
            signals=vault_signals,
            atr=atr_vault,
            blackout_mask=blk_vault,
            initial_balance=_SURVIVAL_BALANCE_USD,
            broker=broker_cfg,
            risk=risk_cfg,
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
            max_holding_bars=max_holding_bars,
        )
        metrics_12 = compute_metrics(bt_12)

        passed, fail_reasons = evaluate_go_nogo(
            oos_metrics=metrics_1000,
            fold_expectancies=wf.fold_expectancies,
            criteria=criteria_cfg,
        )

        record = _build_candidate_record(
            name=strategy.name,
            passed=passed,
            fail_reasons=fail_reasons,
            fold_expectancies=wf.fold_expectancies,
            bt_1000=bt_1000,
            metrics_1000=metrics_1000,
            bt_12=bt_12,
            metrics_12=metrics_12,
        )
        candidate_records.append(record)
        if passed:
            passing_candidates.append((record, strategy))

    winner_name: str | None = None
    winner_model_path: Path | None = None
    candidate_winner_path = out_dir / "winner_model.pkl"
    if passing_candidates:
        winner_record, winner_strategy = max(
            passing_candidates,
            key=lambda item: (
                item[0]["benchmark_1000"]["profit_factor"],
                item[0]["benchmark_1000"]["net_return_pct"],
                item[0]["benchmark_1000"]["trade_count"],
            ),
        )
        winner_name = winner_record["name"]
        winner_model_path = candidate_winner_path
        with winner_model_path.open("wb") as fh:
            pickle.dump(winner_strategy, fh)
    else:
        candidate_winner_path.unlink(missing_ok=True)

    payload: dict[str, Any] = {
        "verdict": "GO" if winner_name is not None else "NO-GO",
        "winner": winner_name,
        "winner_model_path": str(winner_model_path) if winner_model_path is not None else None,
        "split": {
            "total_bars": len(X),
            "dev_bars": len(X_dev),
            "purged_gap_bars": max_holding_bars,
            "vault_bars": len(X_vault),
            "dev_start": str(X_dev.index[0]),
            "dev_end": str(X_dev.index[-1]),
            "vault_start": str(X_vault.index[0]),
            "vault_end": str(X_vault.index[-1]),
        },
        "criteria": asdict(criteria_cfg),
        "candidates": candidate_records,
    }

    scorecard_json_path = out_dir / "scorecard.json"
    scorecard_json_path.write_text(
        json.dumps(_sanitize_for_json(payload), indent=2),
        encoding="utf-8",
    )

    scorecard_md_path = out_dir / "scorecard.md"
    scorecard_md_path.write_text(_render_scorecard_markdown(payload), encoding="utf-8")
    return scorecard_md_path
