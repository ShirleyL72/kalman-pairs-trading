# portfolio optimization for multi-asset strategies

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def mean_variance_weights(returns: pd.DataFrame, target_return: float = None, risk_free: float = 0) -> np.ndarray:
    mu = returns.mean().values * 252
    cov = returns.cov().values * 252
    n = len(mu)
    def portfolio_vol(w):
        return np.sqrt(w.T @ cov @ w)
    def neg_sharpe(w):
        ret = w @ mu
        vol = np.sqrt(w.T @ cov @ w)
        return -(ret - risk_free) / vol if vol > 0 else 1e6
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    if target_return is not None:
        constraints.append({'type': 'eq', 'fun': lambda w: w @ mu - target_return})
    bounds = [(0, 1) for _ in range(n)]
    w0 = np.ones(n) / n
    result = minimize(neg_sharpe, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x if result.success else w0


def min_variance_weights(returns: pd.DataFrame) -> np.ndarray:
    cov = returns.cov().values * 252
    n = len(cov)
    def portfolio_vol(w):
        return w.T @ cov @ w
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(n)]
    w0 = np.ones(n) / n
    result = minimize(portfolio_vol, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x if result.success else w0


def risk_parity_weights(returns: pd.DataFrame, target_vol: float = None) -> np.ndarray:
    cov = returns.cov().values
    n = len(cov)
    def risk_contribution(w):
        port_vol = np.sqrt(w.T @ cov @ w)
        if port_vol < 1e-8:
            return np.ones(n) * 1e6
        marginal = cov @ w / port_vol
        rc = w * marginal
        return rc
    def objective(w):
        rc = risk_contribution(w)
        target_rc = np.mean(rc)
        return np.sum((rc - target_rc)**2)
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(n)]
    w0 = np.ones(n) / n
    result = minimize(objective, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x if result.success else w0


def cointegration_weights(prices: pd.DataFrame, n_assets: int = None) -> np.ndarray:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    data = prices.dropna().values
    if n_assets is None:
        n_assets = data.shape[1]
    result = coint_johansen(data, det_order=0, k_ar_diff=1)
    # eigenvector for largest eigenvalue (most mean-reverting portfolio)
    weights = result.evec[:, 0]
    weights = weights / np.sum(np.abs(weights))
    return weights

def equal_weights(n: int) -> np.ndarray:
    return np.ones(n) / n

if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=252, freq='D')
    rets = pd.DataFrame(np.random.normal(0.001, 0.02, (252, 3)), index=dates, columns=['A','B','C'])
    w_mv = mean_variance_weights(rets)
    w_minvar = min_variance_weights(rets)
    w_rp = risk_parity_weights(rets)
    print(f"Mean-variance weights: {w_mv}")
    print(f"Min variance: {w_minvar}")
    print(f"Risk parity: {w_rp}")