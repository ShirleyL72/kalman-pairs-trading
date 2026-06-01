# event-driven backtest for Kalman filter pairs trading

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from kalman_filter import KalmanFilter
from signal_generator import SignalGenerator

class EventDrivenBacktest:
    def __init__(self, initial_capital: float = 1e6, transaction_cost_bps: float = 5, entry_z: float = 2, exit_z: float = 0.5, delta: float = 1e-4, vt: float = 1e-3):
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.tc_bps = transaction_cost_bps / 10000
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.delta = delta
        self.vt = vt
        self.reset()

    def reset(self):
        self.kf = KalmanFilter(delta=self.delta, vt=self.vt)
        self.signal_gen = SignalGenerator(entry_z=self.entry_z, exit_z=self.exit_z, use_dynamic=False)
        self.position = 0
        self.equity = self.capital
        self.peak = self.capital
        self.trades = []
        self.daily_pnl = []
        self.dates = []
        self.spreads = []
        self.betas = []
        self.zscores = []
        self.entry_z_history = []

    def compute_spread_value(self, y: float, x: float, beta: float) -> float:
        return y - beta * x

    def update_state(self, date, y, x):
        beta, resid = self.kf.update(x, y)
        self.betas.append(beta)
        spread_val = self.compute_spread_value(y, x, beta)
        self.spreads.append(spread_val)

        # compute rolling z-score
        if len(self.spreads) >= 20:
            recent = self.spreads[-20:]
            mean = np.mean(recent)
            std = np.std(recent)
            z = (spread_val - mean) / std if std > 0 else 0
        else:
            z = 0
        self.zscores.append(z)

        new_pos = self.position
        if self.position == 0:
            if z < -self.entry_z:
                new_pos = 1   # long spread
            elif z > self.entry_z:
                new_pos = -1  # short spread
        else:
            if self.position == 1 and z > -self.exit_z:
                new_pos = 0
            elif self.position == -1 and z < self.exit_z:
                new_pos = 0

        # record entry z if position changes from 0 to non-zero
        if self.position == 0 and new_pos != 0:
            self.entry_z_history.append(z)

        # execute trade if position changes
        if new_pos != self.position:
            trade_cost = self.capital * self.tc_bps
            self.capital -= trade_cost
            self.trades.append({'date': date, 'from_pos': self.position, 'to_pos': new_pos, 'cost': trade_cost})
        self.position = new_pos

        # compute PnL for the day
        if len(self.spreads) > 1:
            daily_pnl = self.position * (self.spreads[-1] - self.spreads[-2])
        else:
            daily_pnl = 0
        self.capital += daily_pnl
        self.daily_pnl.append(daily_pnl)
        self.dates.append(date)

        if self.capital > self.peak:
            self.peak = self.capital

    def run(self, prices: pd.DataFrame, asset1: str, asset2: str) -> Dict:
        self.reset()
        dates = prices.index
        for dt in dates:
            y = prices.loc[dt, asset1]
            x = prices.loc[dt, asset2]
            if np.isnan(y) or np.isnan(x):
                continue
            self.update_state(dt, y, x)

        results = pd.DataFrame({
            'date': self.dates,
            'equity': self.initial_capital + np.cumsum(self.daily_pnl),
            'position': [0] + [self.position] * (len(self.daily_pnl)-1) if len(self.daily_pnl)>1 else [0],
            'spread': self.spreads,
            'zscore': self.zscores,
            'daily_pnl': self.daily_pnl
        })

        equity_series = results['equity']
        returns = results['daily_pnl'] / self.initial_capital
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        peak = equity_series.expanding().max()
        dd = (equity_series - peak) / peak
        max_dd = dd.min()
        total_return = (equity_series.iloc[-1] - self.initial_capital) / self.initial_capital
        win_rate = (results['daily_pnl'] > 0).sum() / len(results[results['daily_pnl'] != 0]) if len(results[results['daily_pnl'] != 0]) > 0 else 0
        return {
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'total_return': total_return,
            'win_rate': win_rate,
            'final_equity': equity_series.iloc[-1],
            'results_df': results,
            'trades': self.trades
        }

if __name__ == "__main__":
    from data_fetcher import DataFetcher
    fetcher = DataFetcher()
    df = fetcher.fetch_prices(['KO', 'PEP'], '2015-01-01', '2020-01-01')
    bt = EventDrivenBacktest(initial_capital=1e6, entry_z=2, exit_z=0.5)
    res = bt.run(df, 'KO', 'PEP')
    print(f"Sharpe: {res['sharpe_ratio']:.2f}, MaxDD: {res['max_drawdown']:.2%}, Return: {res['total_return']:.2%}")