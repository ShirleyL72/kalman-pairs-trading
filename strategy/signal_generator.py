# generate trading signals from Kalman filter outputs

import numpy as np
import pandas as pd


class SignalGenerator:
    def __init__(self, entry_z: float = 2, exit_z: float = 0.5, use_dynamic_threshold: bool = True, lookback: int = 60):
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.use_dynamic = use_dynamic_threshold
        self.lookback = lookback

    def compute_spread(self, y: pd.Series, x: pd.Series, betas: np.ndarray, alphas: np.ndarray = None) -> pd.Series:
        if alphas is None:
            alphas = np.zeros(len(betas))
        spread = y.values - (alphas + betas * x.values)
        return pd.Series(spread, index=y.index)

    def compute_zscore(self, spread: pd.Series, use_rolling: bool = True) -> pd.Series:
        if use_rolling:
            mean = spread.rolling(self.lookback, min_periods=10).mean()
            std = spread.rolling(self.lookback, min_periods=10).std()
        else:
            mean = spread.expanding().mean()
            std = spread.expanding().std()
        zscore = (spread - mean) / std
        return zscore

    def generate_signals(self, zscore: pd.Series, volatility_scaling: pd.Series = None) -> pd.DataFrame:
        signals = pd.DataFrame(index=zscore.index)
        signals['zscore'] = zscore
        signals['position'] = 0
        entry = self.entry_z
        exit_thresh = self.exit_z
        if self.use_dynamic and volatility_scaling is not None:
            # dynamic threshold
            vol_ratio = volatility_scaling / volatility_scaling.rolling(self.lookback, min_periods=10).mean()
            entry_dynamic = self.entry_z * vol_ratio
            exit_dynamic = self.exit_z * vol_ratio
        else:
            entry_dynamic = pd.Series(entry, index=zscore.index)
            exit_dynamic = pd.Series(exit_thresh, index=zscore.index)

        pos = 0
        for i in range(len(zscore)):
            z = zscore.iloc[i]
            entry_thresh = entry_dynamic.iloc[i]
            exit_thresh = exit_dynamic.iloc[i]
            if pos == 0:
                if z < -entry_thresh:
                    pos = 1 # long spread
                elif z > entry_thresh:
                    pos = -1 # short spread
            else:
                if pos == 1 and z > -exit_thresh:
                    pos = 0
                elif pos == -1 and z < exit_thresh:
                    pos = 0
            signals.iloc[i, signals.columns.get_loc('position')] = pos
        return signals

def quick_signals(spread: pd.Series, entry_z: float = 2, exit_z: float = 0.5) -> pd.Series:
    gen = SignalGenerator(entry_z=2.0, exit_z=0.5, use_dynamic_threshold=False)
    z = gen.compute_zscore(spread, use_rolling=True)
    df = gen.generate_signals(z)
    return df['position']

if __name__ == "__main__":
    # quick test
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=500, freq='D')
    spread = pd.Series(np.random.randn(500).cumsum() + np.sin(np.linspace(0, 20, 500)), index=dates)
    gen = SignalGenerator(entry_z=2, exit_z=0.5)
    z = gen.compute_zscore(spread)
    signals = gen.generate_signals(z)
    print(signals['position'].value_counts())