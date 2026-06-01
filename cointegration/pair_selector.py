# select best pairs from cointegration candidates

import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from typing import List, Dict

class PairSelector:
    def __init__(self, min_half_life: int = 2, max_half_life: int = 60):
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life

    def compute_half_life(self, spread: pd.Series) -> float:
        spread_lag = spread.shift(1).dropna()
        spread_curr = spread.iloc[1:]
        if len(spread_lag) < 10:
            return np.inf
        model = OLS(spread_curr, spread_lag).fit()
        rho = model.params.iloc[0]
        if rho >= 1:
            return np.inf
        half_life = -np.log(2) / np.log(rho)
        return half_life

    def compute_spread(self, prices: pd.DataFrame, asset1: str, asset2: str, beta: float) -> pd.Series:
        spread = prices[asset1] - beta * prices[asset2]
        return spread

    def rank_pairs(self, prices: pd.DataFrame, candidate_pairs: List[Dict]) -> pd.DataFrame:
        ranked = []
        for pair in candidate_pairs:
            a1 = pair['asset1']
            a2 = pair['asset2']
            beta = pair['beta']
            spread = self.compute_spread(prices, a1, a2, beta)
            spread_clean = spread.dropna()
            if len(spread_clean) < 60:
                continue
            half_life = self.compute_half_life(spread_clean)
            if half_life < self.min_half_life or half_life > self.max_half_life:
                continue
            spread_std = spread_clean.std()
            spread_mean = spread_clean.mean()
            pair['half_life'] = half_life
            pair['spread_std'] = spread_std
            pair['spread_mean'] = spread_mean
            pair['calibrated_beta'] = beta
            ranked.append(pair)
        df = pd.DataFrame(ranked)
        if df.empty:
            return df
        df = df.sort_values(['pvalue', 'half_life']).reset_index(drop=True)
        return df

    def select_top_pair(self, prices: pd.DataFrame, candidate_pairs: List[Dict]) -> Dict:
        df = self.rank_pairs(prices, candidate_pairs)
        if df.empty:
            return {}
        return df.iloc[0].to_dict()

def quick_select(prices: pd.DataFrame, scanner_results: List[Dict]) -> Dict:
    selector = PairSelector()
    return selector.select_top_pair(prices, scanner_results)

if __name__ == "__main__":
    from data_fetcher import DataFetcher
    from pair_scanner import PairScanner
    fetcher = DataFetcher()
    df = fetcher.fetch_prices(['KO', 'PEP', 'XOM', 'CVX'], '2015-01-01', '2020-01-01')
    scanner = PairScanner()
    pairs = scanner.scan_pairs(df, min_corr=0.5)
    if not pairs.empty:
        candidates = pairs.to_dict('records')
        selector = PairSelector()
        ranked = selector.rank_pairs(df, candidates)
        print("Ranked pairs:")
        print(ranked[['asset1', 'asset2', 'pvalue', 'half_life', 'beta']].head())
        top = selector.select_top_pair(df, candidates)
        print("\nTop pair:", top)