# compute mean reversion half-life of a spread series

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS


def half_life_ar1(spread: pd.Series) -> float:
    # AR(1) model: spread_t = rho * spread_{t-1} + epsilon
    spread_clean = spread.dropna()
    if len(spread_clean) < 10:
        return np.inf
    spread_lag = spread_clean.shift(1).dropna()
    spread_curr = spread_clean.iloc[1:]
    if len(spread_lag) < 2:
        return np.inf
    model = OLS(spread_curr, spread_lag).fit()
    rho = model.params.iloc[0]
    if rho >= 1:
        return np.inf
    half_life = -np.log(2) / np.log(rho)
    return half_life


def half_life_ou(spread: pd.Series, dt: float = 1) -> float:
    # Ornstein-Uhlenbeck: dS = theta*(mu - S)dt + sigma dW
    spread_clean = spread.dropna()
    if len(spread_clean) < 10:
        return np.inf
    S_t = spread_clean[:-1].values
    S_t1 = spread_clean[1:].values
    delta = S_t1 - S_t
    X = np.column_stack([np.ones(len(S_t)), S_t])
    try:
        coeff = np.linalg.lstsq(X, delta, rcond=None)[0]
    except:
        return np.inf
    beta = coeff[1]
    if beta >= 0:
        return np.inf
    theta = -beta / dt
    half_life = np.log(2) / theta
    return half_life


def is_mean_reverting(spread: pd.Series, max_half_life: float = 60, min_half_life: float = 2) -> bool:
    hl = half_life_ar1(spread)
    return min_half_life <= hl <= max_half_life


if __name__ == "__main__":
    np.random.seed(42)
    # mean-reversion
    n = 500
    theta = 0.05
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t-1] - theta * spread[t-1] + np.random.normal(0, 0.5)
    s = pd.Series(spread)
    hl1 = half_life_ar1(s)
    hl2 = half_life_ou(s)
    print(f"AR(1) half-life: {hl1:.2f}")
    print(f"OU half-life: {hl2:.2f}")
    print(f"Mean reverting? {is_mean_reverting(s)}")