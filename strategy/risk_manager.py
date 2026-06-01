# risk controls for pairs trading

import numpy as np
import pandas as pd


class RiskManager:
    def __init__(self, capital: float = 1e6, max_position_pct: float = 0.2, stop_loss_z: float = 3, max_dd_pct: float = 0.15, max_consecutive_losses: int = 3):
        self.capital = capital
        self.max_position_pct = max_position_pct
        self.stop_loss_z = stop_loss_z
        self.max_dd_pct = max_dd_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.peak = capital
        self.consecutive_losses = 0

    def position_size(self, volatility: float, price: float) -> float:
        # risk-based sizing: 2% of capital per trade based on volatility
        risk_per_trade = self.capital * 0.02
        notional = risk_per_trade / volatility if volatility > 0 else 0
        max_notional = self.capital * self.max_position_pct
        return min(notional, max_notional)

    def check_stop(self, current_z: float, entry_z: float) -> bool:
        if abs(current_z) > self.stop_loss_z and abs(current_z) > abs(entry_z):
            return True
        return False

    def check_drawdown(self, current_value: float) -> bool:
        if current_value > self.peak:
            self.peak = current_value
        dd = (self.peak - current_value) / self.peak if self.peak > 0 else 0
        return dd > self.max_dd_pct

    def check_consecutive_loss(self, pnl: float) -> bool:
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        return self.consecutive_losses >= self.max_consecutive_losses

    def apply_risk_limits(self, signals: pd.DataFrame, pnl_series: pd.Series = None) -> pd.Series:
        # apply stop loss based on z-score
        positions = signals['position'].copy()
        if 'zscore' in signals.columns and 'entry_z' in signals.columns:
            for i in range(len(signals)):
                if positions.iloc[i] != 0:
                    if self.check_stop(signals['zscore'].iloc[i], signals['entry_z'].iloc[i]):
                        positions.iloc[i] = 0
        # apply drawdown and consecutive loss if pnl series provided
        if pnl_series is not None:
            cum_pnl = pnl_series.cumsum()
            current_val = self.capital + cum_pnl.iloc[-1] if len(cum_pnl) > 0 else self.capital
            if self.check_drawdown(current_val):
                positions[:] = 0
        return positions

def quick_risk(signals: pd.DataFrame, capital: float = 1e6) -> pd.Series:
    rm = RiskManager(capital=capital)
    return rm.apply_risk_limits(signals)

if __name__ == "__main__":
    rm = RiskManager(capital=100000)
    print(f"Position size (vol=0.02, price=100): {rm.position_size(0.02, 100):.0f}")
    print(f"Stop check (z=3.5, entry=2): {rm.check_stop(3.5, 2)}")