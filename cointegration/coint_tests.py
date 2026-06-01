# coint_tests.py - cointegration test functions

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from typing import Tuple, Optional


def engle_granger(y: pd.Series, x: pd.Series) -> Tuple[float, float, pd.Series]:
    # clean data
    data = pd.concat([y, x], axis=1).dropna()
    y_clean = data.iloc[:, 0]
    x_clean = data.iloc[:, 1]
    # OLS regression: y = alpha + beta * x
    X = sm.add_constant(x_clean)
    model = OLS(y_clean, X).fit()
    beta = model.params.iloc[1]
    resid = model.resid
    # ADF test on residuals
    adf_stat, pvalue, _, _, _, _ = adfuller(resid, autolag='AIC')
    return pvalue, beta, resid


def johansen_test(data: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 1) -> dict:
    # data: columns are different assets
    # det_order: -1 = no constant, 0 = constant term, 1 = linear trend
    # k_ar_diff: number of lagged differences in VECM
    data_clean = data.dropna()
    result = coint_johansen(data_clean, det_order, k_ar_diff)
    # trace statistic and critical values
    trace_stats = result.lr1
    crit_vals = result.cvt
    # eigenvalues
    eigvals = result.eig
    # determine rank where trace stat > crit val (at 95%)
    rank = sum(trace_stats > crit_vals[:, 1])
    # eigenvector for the first cointegrating relationship (largest eigenvalue)
    vec = result.evec[:, 0] if rank >= 1 else None
    return {'rank': rank, 'trace_stats': trace_stats, 'crit_vals': crit_vals, 'eigenvalues': eigvals, 'eigenvector': vec}


def adf_test(series: pd.Series) -> float:
    series_clean = series.dropna()
    adf_stat, pvalue, _, _, _, _ = adfuller(series_clean, autolag='AIC')
    return pvalue


def check_stationarity(resid: pd.Series, thresh: float = 0.05) -> bool:
    pval = adf_test(resid)
    return pval < thresh


if __name__ == "__main__":
    import statsmodels.api as sm
    from data_fetcher import DataFetcher
    fetcher = DataFetcher()
    df = fetcher.fetch_prices(['KO', 'PEP'], '2015-01-01', '2020-01-01')
    pval, beta, resid = engle_granger(df['KO'], df['PEP'])
    print(f"Engle-Granger p-value: {pval:.4f}, beta: {beta:.4f}")
    print(f"Residuals stationary? {check_stationarity(resid)}")
    data = fetcher.fetch_prices(['KO', 'PEP', 'XOM'], '2015-01-01', '2020-01-01')
    johansen_result = johansen_test(data, det_order=0, k_ar_diff=1)
    print(f"Johansen rank: {johansen_result['rank']}")