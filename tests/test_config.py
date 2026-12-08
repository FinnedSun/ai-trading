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
