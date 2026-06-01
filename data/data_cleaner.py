"""
data cleaning and preprocessing
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple


class DataCleaner:
    def __init__(self):
        pass

    def clean_missing(self, df: pd.DataFrame, method: str = 'ffill', max_gap: int = 5, max_missing_pct: float = 0.05) -> pd.DataFrame:
        df_clean = df.copy()
        df_clean = df_clean.dropna(how='all')
        missing_ratio = df_clean.isnull().sum() / len(df_clean)
        drop_cols = missing_ratio[missing_ratio > max_missing_pct].index.tolist()
        if drop_cols:
            df_clean = df_clean.drop(columns=drop_cols)
        if method == 'ffill':
            df_clean = df_clean.fillna(method='ffill', limit=max_gap).fillna(method='bfill', limit=max_gap)
        elif method == 'linear':
            df_clean = df_clean.interpolate(method='linear', limit=max_gap, limit_direction='both')
        elif method == 'drop':
            df_clean = df_clean.dropna()
        else:
            raise ValueError("method must be 'ffill', 'linear', or 'drop'")
        df_clean = df_clean.where(df_clean > 0, np.nan)
        df_clean = df_clean.fillna(method='ffill', limit=1).fillna(method='bfill', limit=1)
        return df_clean

    def align_dates(self, df: pd.DataFrame, target_index: Optional[pd.DatetimeIndex] = None) -> pd.DataFrame:
        if target_index is not None:
            df = df.reindex(target_index)
        df = df.sort_index()
        return df

    def filter_dates(self, df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
        return df.loc[start:end]

    def remove_outliers(self, df: pd.DataFrame, method: str = 'zscore', threshold: float = 5.0) -> pd.DataFrame:
        df_out = df.copy()
        if method == 'zscore':
            zscores = np.abs((df - df.mean()) / df.std())
            df_out[zscores > threshold] = np.nan
        elif method == 'iqr':
            Q1 = df.quantile(0.25)
            Q3 = df.quantile(0.75)
            IQR = Q3 - Q1
            df_out[(df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))] = np.nan
        else:
            raise ValueError("method must be 'zscore' or 'iqr'")
        df_out = self.clean_missing(df_out, method='ffill', max_gap=1)
        return df_out

    def resample(self, df: pd.DataFrame, freq: str = 'D', agg: str = 'last') -> pd.DataFrame:
        if agg == 'last':
            return df.resample(freq).last()
        elif agg == 'mean':
            return df.resample(freq).mean()
        elif agg == 'first':
            return df.resample(freq).first()
        else:
            raise ValueError("agg must be 'last', 'mean', or 'first'")

    def get_common_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.dropna(how='any')

    def normalize(self, df: pd.DataFrame, method: str = 'minmax') -> pd.DataFrame:
        if method == 'minmax':
            return (df - df.min()) / (df.max() - df.min())
        elif method == 'zscore':
            return (df - df.mean()) / df.std()
        else:
            raise ValueError("method must be 'minmax' or 'zscore'")


def quick_clean(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    cleaner = DataCleaner()
    return cleaner.clean_missing(df, **kwargs)


if __name__ == "__main__":
    from data_fetcher import DataFetcher
    fetcher = DataFetcher()
    df = fetcher.fetch_prices(['KO', 'PEP'], '2015-01-01', '2020-01-01')
    cleaner = DataCleaner()
    df_clean = cleaner.clean_missing(df, method='ffill', max_gap=3)
    print("Original shape:", df.shape)
    print("Cleaned shape:", df_clean.shape)
    df_aligned = cleaner.align_dates(df_clean)
    print("Aligned shape:", df_aligned.shape)