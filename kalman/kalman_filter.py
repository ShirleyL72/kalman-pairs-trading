# Kalman filter for dynamic hedge ratio estimation

import numpy as np
import pandas as pd
from typing import Tuple


class KalmanFilter:
    def __init__(self, delta: float = 1e-4, vt: float = 1e-3):
        # delta: discount factor for state noise (Q = delta/(1-delta) * I)
        # vt: observation noise variance (R)
        self.delta = delta
        self.vt = vt
        self.wt = delta / (1 - delta) * np.eye(2)
        self.theta = np.zeros(2)
        self.P = np.eye(2) * 1000
        self.R = vt

    def update(self, x_t: float, y_t: float) -> Tuple[float, float]:
        theta_pred = self.theta
        P_pred = self.P + self.wt
        H = np.array([1, x_t])
        y_pred = np.dot(H, theta_pred)
        resid = y_t - y_pred
        S = np.dot(H, np.dot(P_pred, H)) + self.R
        # Kalman gain
        K = np.dot(P_pred, H) / S
        self.theta = theta_pred + K * resid
        self.P = P_pred - np.outer(K, np.dot(H, P_pred))
        return self.theta[1], resid

    def filter_series(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        betas = np.zeros(len(x))
        residuals = np.zeros(len(x))
        for t in range(len(x)):
            betas[t], residuals[t] = self.update(x[t], y[t])
        return betas, residuals

    def set_state(self, alpha: float, beta: float, P: np.ndarray = None):
        self.theta = np.array([alpha, beta])
        if P is not None:
            self.P = P

    def reset(self):
        self.theta = np.zeros(2)
        self.P = np.eye(2) * 1000


def demo():
    # simulate a pair with slowly changing beta
    np.random.seed(42)
    n = 200
    true_beta = np.linspace(1.2, 0.8, n) + np.random.normal(0, 0.01, n)
    alpha = 0.5
    x = np.cumsum(np.random.normal(0, 1, n))
    y = alpha + true_beta * x + np.random.normal(0, 0.5, n)
    kf = KalmanFilter(delta=1e-3, vt=1)
    betas, resids = kf.filter_series(x, y)
    print(f"Final estimated beta: {betas[-1]:.4f}, true: {true_beta[-1]:.4f}")
    print(f"Mean residual: {np.mean(resids):.4f}, std: {np.std(resids):.4f}")


if __name__ == "__main__":
    demo()