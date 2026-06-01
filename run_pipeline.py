# Kalman pairs trading pipeline

import numpy as np
import pandas as pd
from data_fetcher import DataFetcher
from data_cleaner import DataCleaner
from kalman_filter import KalmanFilter
from signal_generator import SignalGenerator
from vectorized import VectorizedBacktest
from performance import PerformanceMetrics

def main():
    print("Kalman Filter Pairs Trading Pipeline")

    print("\nLoading data...")
    fetcher = DataFetcher(cache_dir="./data/cache")
    symbols = ['KO', 'PEP']
    start_date = '2015-01-01'
    end_date = '2025-06-01'
    df_raw = fetcher.fetch_prices(symbols, start_date, end_date, use_cache=True)
    print(f"Raw data shape: {df_raw.shape}")

    print("\nCleaning data...")
    cleaner = DataCleaner()
    df_clean = cleaner.clean_missing(df_raw, method='ffill', max_missing_pct=0.05)
    print(f"Cleaned shape: {df_clean.shape}")
    print(f"Date range: {df_clean.index[0].date()} to {df_clean.index[-1].date()}")

    # Kalman filter
    print("\nRunning Kalman filter...")
    x = df_clean[symbols[1]].values
    y = df_clean[symbols[0]].values
    kf = KalmanFilter(delta=1e-4, vt=1e-3)
    betas, residuals = kf.filter_series(x, y)
    print(f"Final beta (hedge ratio): {betas[-1]:.4f}")
    print(f"Mean residual: {np.mean(residuals):.6f}")

    # Generate trading signals
    print("\nGenerating signals...")
    spread = pd.Series(y - betas * x, index=df_clean.index)
    gen = SignalGenerator(entry_z=2.0, exit_z=0.5, use_dynamic=False)
    zscore = gen.compute_zscore(spread, use_rolling=True)
    signals_df = gen.generate_signals(zscore)
    positions = signals_df['position']
    n_trades = (positions.diff().fillna(0) != 0).sum()
    print(f"Total position changes (trades): {n_trades}")

    # Backtest
    print("\nRunning vectorized backtest...")
    bt = VectorizedBacktest(initial_capital=1_000_000, transaction_cost_bps=5.0)
    results = bt.run(df_clean, symbols[0], symbols[1], betas, positions)

    # Performance metrics
    print("\nComputing performance metrics...")
    equity = results['equity_curve']
    returns = equity.pct_change().dropna()
    pm = PerformanceMetrics(risk_free_rate=0.0)
    metrics = pm.compute_all(equity, returns)

    print("Performance Summary:")
    print(f"Sharpe Ratio (annual):   {metrics['sharpe_ratio']:.2f}")
    print(f"Total Return:            {metrics['total_return']:.2%}")
    print(f"Annual Return:           {metrics['annual_return']:.2%}")
    print(f"Volatility (annual):     {metrics['volatility']:.2%}")
    print(f"Max Drawdown:            {metrics['max_drawdown']:.2%}")
    print(f"Calmar Ratio:            {metrics['calmar_ratio']:.2f}")
    print(f"Win Rate:                {metrics['win_rate']:.2%}")
    print(f"Profit Factor:           {metrics['profit_factor']:.2f}")
    print(f"Final Equity:            ${equity.iloc[-1]:,.2f}")

    try:
        import matplotlib.pyplot as plt
        print("\nGenerating equity curve plot...")
        plt.figure(figsize=(12, 5))
        plt.plot(equity.index, equity.values, linewidth=1.5)
        plt.title('Equity Curve - Kalman Pairs Trading', fontsize=14)
        plt.ylabel('Portfolio Value ($)')
        plt.xlabel('Date')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('equity_curve.png', dpi=150)
        print("Saved equity curve to equity_curve.png")
    except ImportError:
        print("matplotlib not installed")

    print("\nPipeline finished successfully.\n")

if __name__ == "__main__":
    main()