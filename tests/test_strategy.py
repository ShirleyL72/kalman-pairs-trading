# unit tests for strategy components

import numpy as np
import pandas as pd
from signal_generator import SignalGenerator
from half_life import half_life_ar1, is_mean_reverting
from risk_manager import RiskManager

def test_signal_generator_zscore():
    gen = SignalGenerator(entry_z=2, exit_z=0.5, use_dynamic=False)
    spread = pd.Series(np.random.randn(100))
    z = gen.compute_zscore(spread, use_rolling=True)
    assert len(z) == len(spread)
    assert not z.isnull().all()

def test_signal_generator_position_logic():
    gen = SignalGenerator(entry_z=2, exit_z=0.5, use_dynamic=False)
    # create a spread that crosses -2 then returns
    spread = pd.Series([0, 0, -3, -2.5, -1, 0, 0])
    z = gen.compute_zscore(spread, use_rolling=False)
    signals = gen.generate_signals(z)
    # first non-zero should be long (position 1) after z < -2, then exit when z > -0.5
    pos_series = signals['position']
    assert pos_series.iloc[2] == 1 or pos_series.iloc[3] == 1
    assert pos_series.iloc[-1] == 0

def test_half_life_positive():
    np.random.seed(42)
    n = 300
    theta = 0.05
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t-1] - theta * spread[t-1] + np.random.normal(0, 0.5)
    hl = half_life_ar1(pd.Series(spread))
    assert hl > 0
    assert hl < 100

def test_is_mean_reverting():
    np.random.seed(42)
    theta = 0.05
    spread_mr = np.zeros(200)
    for t in range(1, 200):
        spread_mr[t] = spread_mr[t-1] - theta * spread_mr[t-1] + np.random.normal(0, 0.5)
    assert is_mean_reverting(pd.Series(spread_mr), max_half_life=60) == True
    # random walk
    rw = np.cumsum(np.random.normal(0, 1, 200))
    assert is_mean_reverting(pd.Series(rw), max_half_life=60) == False

def test_risk_manager_stop():
    rm = RiskManager(stop_loss_z=3)
    assert rm.check_stop(3.5, 2) == True
    assert rm.check_stop(2.5, 2) == False

def test_risk_manager_drawdown():
    rm = RiskManager(capital=100000, max_dd_pct=0.1)
    rm.peak = 100000
    assert rm.check_drawdown(90000) == True  # 10% drawdown
    assert rm.check_drawdown(95000) == False

def test_risk_manager_consecutive_losses():
    rm = RiskManager(max_consecutive_losses=2)
    rm.check_consecutive_loss(-100)
    rm.check_consecutive_loss(-50)
    # trigger after two losses
    assert rm.check_consecutive_loss(-10) == True
    rm.consecutive_losses = 0
    rm.check_consecutive_loss(100)
    assert rm.consecutive_losses == 0  # reset

if __name__ == "__main__":
    test_signal_generator_zscore()
    test_signal_generator_position_logic()
    test_half_life_positive()
    test_is_mean_reverting()
    test_risk_manager_stop()
    test_risk_manager_drawdown()
    test_risk_manager_consecutive_losses()
    print("All strategy tests passed.")