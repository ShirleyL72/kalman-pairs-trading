# Kalman Filter Pairs Trading – Statistical Arbitrage with XLE & CVX

## Project Overview

This project implements statistical arbitrage using a Kalman filter for online parameter learning in a state‑space model. It features dynamic pairs trading, half‑life mean reversion, risk management, and walk‑forward validation. The pipeline includes data fetching, cointegration screening, Kalman filtering, signal generation, backtesting, and robustness analysis.

## Key Features

- **Data Pipeline**: Automatically fetches daily adjusted prices from Yahoo Finance, cleans missing values, and aligns dates.
- **Cointegration Analysis**: Scans pairs using the Engle‑Granger test with FDR correction.
- **Kalman Filter**: Kalman filter with online parameter estimation (grid search on log‑likelihood) to track time‑varying alpha and beta.
- **Trading Strategy**: Generates long/short spread positions based on the rolling z‑score of the Kalman residuals.
- **Backtesting Engine**: Vectorized backtest with transaction costs, position sizing, and performance metrics (Sharpe, max drawdown, win rate, profit factor).
- **Robustness Checks**: Walk‑forward validation, sensitivity to transaction costs and threshold parameters, tests on different time periods.

## Methodology

1. **Pair Selection**  
   - Asset pool: XLE (Energy sector ETF) and CVX (Chevron).  
   - Time period: 2021‑2022 (initial cointegration search), extended to 2020‑2023 for robustness.  
   - Cointegration test: Engle‑Granger p‑value = 0.017, half‑life = 24 days.

2. **Kalman Filter Setup**  
   - State vector: θ = [α, β]ᵀ (intercept and hedge ratio).  
   - Observation: `XLE_t = α_t + β_t·CVX_t + ε_t`.  
   - Parameters optimized through maximum likelihood: δ = 2.64e-6 (very slow beta drift), vt = 2.98e-3 (observation noise).

3. **Trading Rule**  
   - Entry: when the rolling 60‑day z‑score of the Kalman residual exceeds ±2.5 (or ±1.5 in sensitivity tests).  
   - Exit: when the z‑score crosses back to ±0.2.  
   - One‑unit spread position (long = buy XLE, sell β·CVX; short = sell XLE, buy β·CVX).

4. **Backtest Settings**  
   - Initial capital: $1,000,000.  
   - Transaction cost: 0.5 bps per trade.  
   - No leverage, no short‑sale restrictions beyond the pair’s natural short leg.

## Key Results

### Statistical Cointegration (2021‑2022)
- **Engle‑Granger p‑value**: 0.017, significant at the 5% level.  
- **Half‑life of mean reversion**: 24 days, suitable for a medium‑frequency pairs strategy.

### Backtest Performance (Entry = 2.5σ, Exit = 0.2σ, Cost = 0.5 bps)

Sharpe Ratio (ann.): –2.87
Total Return: –0.08%
Max Drawdown: –0.08%
Win Rate: 29.17%
Trades: ~10

The strategy barely lost money, but the negative Sharpe indicates that the small losses were accompanied by unnecessary volatility. The win rate improved to ~29% compared to stricter thresholds, but still insufficient to overcome frictions.

### Robustness – Walk‑Forward Test (2020‑2023)
Two thresholds were tested on an expanding window (252 days training, 21 days test):

| Entry | Trading days | Sharpe (ann.) | Total Return | Win Rate |
|-------|--------------|---------------|--------------|----------|
| 2.5σ  | 3            | –             | –            | –        |
| 1.5σ  | 11           | –2.14         | –0.09%       | 10%      |

- With a tight threshold (2.5σ), the strategy was almost always flat.  
- With a looser threshold (1.5σ), more signals appeared (mostly in 2022), but the strategy still lost money after costs and had a very low win rate.

### Transaction Cost Sensitivity

Varying costs from 0.1 to 5 bps barely changed the Sharpe ratio (always around –3.24). This implies the strategy’s raw expected return is already near zero, and transaction costs only slightly magnify the loss.

## Conclusion

Even though XLE-CVX passes the standard cointegration tests, they did not yield a profitable statistical arbitrage strategy during 2020‑2023 under a simple threshold rule. The main findings are:

- Statistical significance does not guarantee trading profitability – the mean reversion is weak.
- Transaction costs are not the primary issue – the strategy fails even with zero costs.  
- Parameter choice dramatically affects behaviour – a small change in entry threshold can turn an inactive strategy into an active but still unprofitable one.  
- Walk‑forward validation is essential – the strategy’s performance is unstable across time, reinforcing the need for adaptive models.

## Future Improvements

* Volatility‑scaled position sizing to normalise risk per trade.
* Multi‑asset basket (e.g., principal components of several cointegrated pairs) to diversify.
* Use reinforcement learning for adaptive threshold selection.
* Realistic execution simulation including bid‑ask bounce and market impact.