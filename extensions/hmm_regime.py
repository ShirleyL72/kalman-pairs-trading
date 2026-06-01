# market regime detection using Hidden Markov Models

import numpy as np
import pandas as pd
from hmmlearn import hmm


class HMMRegimeDetector:
    def __init__(self, n_regimes: int = 2, covariance_type: str = 'full', random_state: int = 42):
        self.n_regimes = n_regimes
        self.model = hmm.GaussianHMM(n_components=n_regimes, covariance_type=covariance_type, random_state=random_state)
        self.fitted = False

    def fit(self, returns: pd.Series) -> None:
        X = returns.dropna().values.reshape(-1, 1)
        self.model.fit(X)
        self.fitted = True

    def predict_regimes(self, returns: pd.Series) -> pd.Series:
        if not self.fitted:
            raise ValueError("Model not fitted yet")
        X = returns.dropna().values.reshape(-1, 1)
        states = self.model.predict(X)
        idx = returns.dropna().index
        return pd.Series(states, index=idx)

    def regime_probabilities(self, returns: pd.Series) -> pd.DataFrame:
        if not self.fitted:
            raise ValueError("Model not fitted yet")
        X = returns.dropna().values.reshape(-1, 1)
        probs = self.model.predict_proba(X)
        idx = returns.dropna().index
        cols = [f'regime_{i}_prob' for i in range(self.n_regimes)]
        return pd.DataFrame(probs, index=idx, columns=cols)

    def add_regime_feature(self, returns: pd.Series) -> pd.Series:
        regimes = self.predict_regimes(returns)
        return regimes.reindex(returns.index)


def quick_detect(returns: pd.Series, n_regimes: int = 2) -> pd.Series:
    detector = HMMRegimeDetector(n_regimes=n_regimes)
    detector.fit(returns)
    return detector.predict_regimes(returns)

if __name__ == "__main__":
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=500, freq='D')
    regime = np.random.choice([0,1], size=500, p=[0.7,0.3])
    returns = np.zeros(500)
    for t in range(500):
        if regime[t] == 0:
            returns[t] = np.random.normal(0.001, 0.01)
        else:
            returns[t] = np.random.normal(-0.002, 0.03)
    ret_series = pd.Series(returns, index=dates)
    detector = HMMRegimeDetector(n_regimes=2)
    detector.fit(ret_series)
    pred = detector.predict_regimes(ret_series)
    print(f"Predicted regimes first 10: {pred.head(10).values}")