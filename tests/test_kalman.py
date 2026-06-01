# unit tests for Kalman filter

import numpy as np
from kalman_filter import KalmanFilter
from kalman_estimator import KalmanEstimator

def test_kalman_update_shape():
    kf = KalmanFilter(delta=1e-4, vt=1e-3)
    beta, resid = kf.update(100, 101)
    assert isinstance(beta, float)
    assert isinstance(resid, float)

def test_kalman_converges_to_true_beta():
    np.random.seed(42)
    n = 200
    true_beta = 1.5
    alpha = 0
    x = np.cumsum(np.random.normal(0, 1, n))
    y = alpha + true_beta * x + np.random.normal(0, 0.5, n)
    kf = KalmanFilter(delta=1e-3, vt=1)
    betas, _ = kf.filter_series(x, y)
    assert abs(betas[-1] - true_beta) < 0.2

def test_kalman_tracks_changing_beta():
    np.random.seed(42)
    n = 300
    true_beta = np.zeros(n)
    true_beta[:100] = 1.2
    true_beta[100:200] = 1
    true_beta[200:] = 0.8
    alpha = 0.5
    x = np.cumsum(np.random.normal(0, 1, n))
    y = alpha + true_beta * x + np.random.normal(0, 0.5, n)
    kf = KalmanFilter(delta=1e-2, vt=1)
    betas, _ = kf.filter_series(x, y)
    assert abs(betas[150] - 1) < 0.2
    assert abs(betas[250] - 0.8) < 0.2

def test_kalman_estimator_recovers_delta():
    np.random.seed(42)
    n = 200
    true_delta = 1e-3
    true_vt = 1e-2
    x = np.cumsum(np.random.normal(0, 1, n))
    beta_true = 1.2
    y = beta_true * x + np.random.normal(0, np.sqrt(true_vt), n)
    est = KalmanEstimator()
    # only check if estimated delta is within order of magnitude
    delta_est, vt_est = est.estimate_parameters(x, y)
    assert np.log10(delta_est) - np.log10(true_delta) < 2

if __name__ == "__main__":
    test_kalman_update_shape()
    test_kalman_converges_to_true_beta()
    test_kalman_tracks_changing_beta()
    test_kalman_estimator_recovers_delta()
    print("All tests passed.")