# parameter estimation for Kalman filter (grid search on log-likelihood)

import numpy as np
import pandas as pd
from typing import Tuple
from .kalman_filter import KalmanFilter


class KalmanEstimator:
    def __init__(self, delta_candidates: np.ndarray = None, vt_candidates: np.ndarray = None):
        if delta_candidates is None:
            self.delta_candidates = np.logspace(-6, -2, 20)
        else:
            self.delta_candidates = delta_candidates
        if vt_candidates is None:
            self.vt_candidates = np.logspace(-4, 0, 20)
        else:
            self.vt_candidates = vt_candidates

    def compute_log_likelihood(self, x: np.ndarray, y: np.ndarray, delta: float, vt: float) -> float:
        kf = KalmanFilter(delta=delta, vt=vt)
        log_lik = 0
        theta = np.zeros(2)
        P = np.eye(2) * 1000
        wt = delta / (1 - delta) * np.eye(2)
        for t in range(len(x)):
            theta_pred = theta
            P_pred = P + wt
            H = np.array([1, x[t]])
            y_pred = np.dot(H, theta_pred)
            resid = y[t] - y_pred
            S = np.dot(H, np.dot(P_pred, H)) + vt
            log_lik -= 0.5 * (np.log(2 * np.pi * S) + resid**2 / S)
            K = np.dot(P_pred, H) / S
            theta = theta_pred + K * resid
            P = P_pred - np.outer(K, np.dot(H, P_pred))
        return log_lik

    def estimate_parameters(self, x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        best_loglik = -np.inf
        best_delta = None
        best_vt = None
        for delta in self.delta_candidates:
            for vt in self.vt_candidates:
                ll = self.compute_log_likelihood(x, y, delta, vt)
                if ll > best_loglik:
                    best_loglik = ll
                    best_delta = delta
                    best_vt = vt
        return best_delta, best_vt

    def fit(self, x: np.ndarray, y: np.ndarray) -> KalmanFilter:
        delta, vt = self.estimate_parameters(x, y)
        return KalmanFilter(delta=delta, vt=vt)


def estimate_from_prices(prices: pd.DataFrame, asset1: str, asset2: str) -> KalmanFilter:
    x = prices[asset2].values
    y = prices[asset1].values
    estimator = KalmanEstimator()
    return estimator.fit(x, y)


if __name__ == "__main__":
    from data_fetcher import DataFetcher
    fetcher = DataFetcher()
    df = fetcher.fetch_prices(['KO', 'PEP'], '2015-01-01', '2020-01-01')
    x = df['PEP'].values
    y = df['KO'].values
    est = KalmanEstimator()
    delta_opt, vt_opt = est.estimate_parameters(x, y)
    print(f"Optimal delta: {delta_opt:.2e}, vt: {vt_opt:.2e}")
    kf = est.fit(x, y)
    betas, resids = kf.filter_series(x, y)
    print(f"Final beta: {betas[-1]:.4f}")