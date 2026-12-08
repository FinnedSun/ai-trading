"""Tests for Phase 1 locked-vault experiment runner and Go/No-Go scorecard."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from xauusd_lab.config import GoNoGoCriteria
from xauusd_lab.experiment import evaluate_go_nogo, run_phase1_lab


def _make_synthetic_df(periods: int = 600, seed: int = 99) -> pd.DataFrame:
    idx = pd.date_range("2026-08-01 00:00", periods=periods, freq="15min", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 2600.0 + np.cumsum(rng.normal(0, 0.8, len(idx)))
    return pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": rng.integers(50, 200, len(idx)),
        },
        index=idx,
    )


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
    df = _make_synthetic_df(periods=600, seed=99)
    report_path = run_phase1_lab(df, output_dir=tmp_path)
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "NO-GO" in text
    assert "$12" in text
    assert not (tmp_path / "winner_model.pkl").exists()

    json_path = tmp_path / "scorecard.json"
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "NO-GO"
    assert payload["winner"] is None
    assert payload["split"]["purged_gap_bars"] == 24
    names = {c["name"] for c in payload["candidates"]}
    assert names == {
        "baseline_trend",
        "baseline_mean_reversion",
        "lightgbm",
        "xgboost",
        "meta_labeling",
    }
    for cand in payload["candidates"]:
        assert "benchmark_1000" in cand
        assert "survival_12" in cand
        assert "stopped_out" in cand["survival_12"]
        assert "min_lot_override_count" in cand["survival_12"]


def test_phase1_lab_saves_winner_model_when_go_passes(tmp_path: Path):
    df = _make_synthetic_df(periods=600, seed=42)
    permissive = GoNoGoCriteria(
        min_oos_profit_factor=0.0,
        min_positive_fold_ratio=0.0,
        max_benchmark_drawdown_pct=1.0,
        min_oos_trades=0,
    )
    report_path = run_phase1_lab(df, output_dir=tmp_path, criteria=permissive)
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "**GO**" in text

    winner_pkl = tmp_path / "winner_model.pkl"
    assert winner_pkl.exists()
    with winner_pkl.open("rb") as fh:
        model = pickle.load(fh)
    assert hasattr(model, "predict_signals")


def test_run_phase1_cli_with_m15_csv(tmp_path: Path):
    df = _make_synthetic_df(periods=400, seed=7)
    csv_path = tmp_path / "m15.csv"
    df_out = df.reset_index().rename(columns={"index": "timestamp"})
    df_out.to_csv(csv_path, index=False)

    out_dir = tmp_path / "artifacts"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_phase1.py",
            "--m15-csv",
            str(csv_path),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "scorecard.md").exists()
    assert (out_dir / "scorecard.json").exists()
