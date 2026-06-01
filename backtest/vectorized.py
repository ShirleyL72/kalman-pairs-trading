# vectorized backtest for pairs trading

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional

class VectorizedBacktest:
    def __init__(self, initial_capital: float = 1e6, transaction_cost_bps: float = 5, borrow_cost_bps: float = 0):
        self.initial_capital = initial_capital
        self.tc_bps = transaction_cost_bps / 10000
        self.borrow_cost = borrow_cost_bps / 10000

    def compute_spread_pnl(self, prices: pd.DataFrame, asset1: str, asset2: str, betas: np.ndarray, positions: pd.Series) -> pd.Series:
        p1 = prices[asset1].values
        p2 = prices[asset2].values
        spread = p1 - betas * p2
        spread_change = np.diff(spread, prepend=spread[0])
        pnl = positions.values * spread_change
        return pd.Series(pnl, index=prices.index)

    def apply_trading_costs(self, positions: pd.Series, pnl_raw: pd.Series) -> pd.Series:
        pos_change = positions.diff().fillna(0).abs()
        # assume cost = position_change * avg_spread_notional * tc_bps
        costs = pos_change * self.initial_capital * self.tc_bps
        pnl_net = pnl_raw - costs
        return pnl_net

    def compute_metrics(self, pnl_series: pd.Series, returns: pd.Series = None) -> Dict:
        cum_pnl = pnl_series.cumsum()
        equity = self.initial_capital + cum_pnl
        if returns is None:
            returns = pnl_series / self.initial_capital
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        # max drawdown
        peak = equity.expanding().max()
        drawdown = (equity - peak) / peak
        max_dd = drawdown.min()
        # total return
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        # win rate
        win_rate = (pnl_series > 0).sum() / len(pnl_series[pnl_series != 0]) if len(pnl_series[pnl_series != 0]) > 0 else 0
        return {
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'total_return': total_return,
            'win_rate': win_rate,
            'final_equity': equity.iloc[-1]
        }

    def run(self, prices: pd.DataFrame, asset1: str, asset2: str, betas: np.ndarray, signals: pd.Series) -> Dict:
        # signals
        pnl_raw = self.compute_spread_pnl(prices, asset1, asset2, betas, signals)
        pnl_net = self.apply_trading_costs(signals, pnl_raw)
        returns = pnl_net / self.initial_capital
        metrics = self.compute_metrics(pnl_net, returns)
        # trade log
        trades = []
        pos_change = signals.diff().fillna(0)
        for date in signals.index[pos_change != 0]:
            trades.append({'date': date, 'position': signals.loc[date], 'change': pos_change.loc[date]})
        metrics['trade_log'] = trades
        metrics['equity_curve'] = self.initial_capital + pnl_net.cumsum()
        return metrics

def quick_backtest(prices: pd.DataFrame, asset1: str, asset2: str, betas: np.ndarray, signals: pd.Series) -> Dict:
    bt = VectorizedBacktest()
    return bt.run(prices, asset1, asset2, betas, signals)

if __name__ == "__main__":
    from data_fetcher import DataFetcher
    from kalman_filter import KalmanFilter
    from signal_generator import SignalGenerator

    fetcher = DataFetcher()
    df = fetcher.fetch_prices(['KO', 'PEP'], '2015-01-01', '2020-01-01')
    x = df['PEP'].values
    y = df['KO'].values
    kf = KalmanFilter(delta=1e-4, vt=1e-3)
    betas, resids = kf.filter_series(x, y)
    spread = y - betas * x
    gen = SignalGenerator(entry_z=2, exit_z=0.5)
    z = gen.compute_zscore(pd.Series(spread, index=df.index))
    signals = gen.generate_signals(z)['position']
    bt = VectorizedBacktest()
    results = bt.run(df, 'KO', 'PEP', betas, signals)
    print(f"Sharpe: {results['sharpe_ratio']:.2f}, MaxDD: {results['max_drawdown']:.2%}, Return: {results['total_return']:.2%}")