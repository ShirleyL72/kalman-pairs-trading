# performance.py - performance metrics for backtest results

import numpy as np
import pandas as pd
from typing import Dict, Optional


class PerformanceMetrics:
    def __init__(self, risk_free_rate: float = 0):
        self.rf = risk_free_rate

    def sharpe_ratio(self, returns: pd.Series, annualize: bool = True, periods_per_year: int = 252) -> float:
        excess = returns - self.rf
        if len(excess) < 2 or excess.std() == 0:
            return 0
        sharpe = excess.mean() / excess.std()
        if annualize:
            sharpe = sharpe * np.sqrt(periods_per_year)
        return sharpe

    def max_drawdown(self, equity: pd.Series) -> float:
        peak = equity.expanding().max()
        drawdown = (equity - peak) / peak
        return drawdown.min()

    def calmar_ratio(self, equity: pd.Series, periods_per_year: int = 252) -> float:
        # Calmar = annualized return / max drawdown (absolute value)
        total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        years = len(equity) / periods_per_year
        annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        mdd = self.max_drawdown(equity)
        if mdd == 0:
            return np.inf
        return annual_return / abs(mdd)

    def win_rate(self, pnl_series: pd.Series) -> float:
        trades = pnl_series[pnl_series != 0]
        if len(trades) == 0:
            return 0
        return (trades > 0).sum() / len(trades)

    def profit_factor(self, pnl_series: pd.Series) -> float:
        gross_profit = pnl_series[pnl_series > 0].sum()
        gross_loss = abs(pnl_series[pnl_series < 0].sum())
        if gross_loss == 0:
            return np.inf
        return gross_profit / gross_loss

    def annual_return(self, equity: pd.Series, periods_per_year: int = 252) -> float:
        total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        years = len(equity) / periods_per_year
        if years <= 0:
            return 0
        return (1 + total_return) ** (1 / years) - 1

    def volatility(self, returns: pd.Series, annualize: bool = True, periods_per_year: int = 252) -> float:
        vol = returns.std()
        if annualize:
            vol = vol * np.sqrt(periods_per_year)
        return vol

    def compute_all(self, equity: pd.Series, returns: pd.Series = None, pnl: pd.Series = None) -> Dict:
        if returns is None:
            if pnl is not None:
                returns = pnl / equity.iloc[0]
            else:
                returns = equity.pct_change().dropna()
        if pnl is None and returns is not None:
            pnl = returns * equity.iloc[0]  # approximate
        equity = equity.copy()
        metrics = {
            'sharpe_ratio': self.sharpe_ratio(returns),
            'max_drawdown': self.max_drawdown(equity),
            'calmar_ratio': self.calmar_ratio(equity),
            'annual_return': self.annual_return(equity),
            'volatility': self.volatility(returns),
            'win_rate': self.win_rate(pnl) if pnl is not None else 0,
            'profit_factor': self.profit_factor(pnl) if pnl is not None else 0,
        }
        return metrics

def quick_metrics(equity: pd.Series, returns: pd.Series = None) -> Dict:
    pm = PerformanceMetrics()
    return pm.compute_all(equity, returns)

if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=252, freq='D')
    equity = 1e6 + np.cumsum(np.random.normal(0, 10000, 252))
    equity = pd.Series(equity, index=dates)
    returns = equity.pct_change().dropna()
    pm = PerformanceMetrics()
    print(pm.compute_all(equity, returns))