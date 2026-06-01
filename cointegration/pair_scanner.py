# find cointegrated pairs

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
import statsmodels.api as sm
from typing import List, Tuple, Dict
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class PairScanner:
    def __init__(self, pvalue_thresh: float = 0.05, fdr_control: bool = True):
        self.pvalue_thresh = pvalue_thresh
        self.fdr_control = fdr_control

    def filter_by_correlation(self, prices: pd.DataFrame, min_corr: float = 0.7) -> List[Tuple[str, str]]:
        # compute correlation matrix
        corr = prices.corr()
        pairs = []
        n = len(corr.columns)
        for i in range(n):
            for j in range(i+1, n):
                if abs(corr.iloc[i, j]) >= min_corr:
                    pairs.append((corr.columns[i], corr.columns[j]))
        return pairs

    def engle_granger_test(self, y: pd.Series, x: pd.Series) -> float:
        X = sm.add_constant(x)
        model = OLS(y, X).fit()
        resid = model.resid
        adf_stat, pvalue, _, _, _, _ = adfuller(resid, autolag='AIC')
        return pvalue

    def scan_pairs(self, prices: pd.DataFrame, min_corr: float = 0.7) -> pd.DataFrame:
        # correlation screening
        corr_pairs = self.filter_by_correlation(prices, min_corr)
        if len(corr_pairs) == 0:
            return pd.DataFrame(columns=['asset1', 'asset2', 'pvalue', 'beta', 'hedge_ratio'])
        # Engle-Granger test for each pair
        results = []
        for a1, a2 in corr_pairs:
            y = prices[a1]
            x = prices[a2]
            valid = pd.concat([y, x], axis=1).dropna()
            if len(valid) < 60:
                continue
            y_clean = valid.iloc[:,0]
            x_clean = valid.iloc[:,1]
            pval = self.engle_granger_test(y_clean, x_clean)
            # hedge ratio
            X = sm.add_constant(x_clean)
            model = OLS(y_clean, X).fit()
            beta = model.params.iloc[1]
            results.append({'asset1': a1, 'asset2': a2, 'pvalue': pval, 'beta': beta, 'hedge_ratio': beta})
        df_res = pd.DataFrame(results)
        if df_res.empty:
            return df_res
        # multiple hypothesis correction (FDR)
        if self.fdr_control:
            df_res = self._fdr_correction(df_res)
        else:
            df_res = df_res[df_res['pvalue'] < self.pvalue_thresh]
        df_res = df_res.sort_values('pvalue').reset_index(drop=True)
        return df_res

    def _fdr_correction(self, df: pd.DataFrame) -> pd.DataFrame:
        # Benjamini-Hochberg procedure
        df_sorted = df.sort_values('pvalue').reset_index(drop=True)
        m = len(df_sorted)
        df_sorted['rank'] = range(1, m+1)
        df_sorted['qvalue'] = df_sorted['pvalue'] * m / df_sorted['rank']
        df_sorted['reject'] = df_sorted['qvalue'] < self.pvalue_thresh
        return df_sorted[df_sorted['reject']].copy()

    def get_top_pairs(self, prices: pd.DataFrame, top_k: int = 3, min_corr: float = 0.7) -> List[Dict]:
        df = self.scan_pairs(prices, min_corr)
        if df.empty:
            return []
        top = df.head(top_k)
        return top.to_dict('records')


def quick_scan(prices: pd.DataFrame, top_k: int = 1) -> Dict:
    scanner = PairScanner()
    top_pairs = scanner.get_top_pairs(prices, top_k=top_k)
    if top_pairs:
        return top_pairs[0]
    else:
        return {}


if __name__ == "__main__":
    import statsmodels.api as sm
    # test with sample data
    from data_fetcher import DataFetcher
    fetcher = DataFetcher()
    df = fetcher.fetch_prices(['KO', 'PEP', 'XOM', 'CVX'], '2015-01-01', '2020-01-01')
    df_clean = df.dropna()
    scanner = PairScanner()
    pairs_df = scanner.scan_pairs(df_clean, min_corr=0.5)
    print("Cointegrated pairs (FDR corrected):")
    print(pairs_df)
    top = scanner.get_top_pairs(df_clean, top_k=2)
    print("\nTop pairs:")
    for p in top:
        print(p)