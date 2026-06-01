"""
fetch and clean stock price data from Yahoo Finance
"""

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataFetcher:
    def __init__(self, cache_dir: str = "./data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_prices(self, symbols: List[str], start: str, end: str, use_cache: bool = True, auto_adjust: bool = True, interval: str = "1d") -> pd.DataFrame:
        cache_key = f"{'_'.join(sorted(symbols))}_{start}_{end}_{interval}.csv"
        cache_path = self.cache_dir / cache_key
        if use_cache and cache_path.exists():
            logger.info(f"Loading from cache: {cache_path}")
            return pd.read_csv(cache_path, index_col=0, parse_dates=True)

        logger.info(f"Downloading from Yahoo: {symbols}, {start} -> {end}")
        data = yf.download(tickers=symbols, start=start, end=end, interval=interval, auto_adjust=auto_adjust, group_by='ticker', threads=True, progress=False)

        if data.empty:
            raise ValueError(f"No data for {symbols}")

        if isinstance(data.columns, pd.MultiIndex):
            df = data.xs('Close', level='Price', axis=1).copy()
        else:
            if 'Close' in data.columns:
                df = data[['Close']].copy()
                df.columns = [symbols[0]] if len(symbols) == 1 else symbols
            else:
                df = data[['Adj Close']].copy()
                df.columns = [symbols[0]]

        if set(df.columns) != set(symbols):
            df = df[symbols]

        df = df.sort_index()
        df = df.astype(float)

        if use_cache:
            df.to_csv(cache_path)
        return df

    def clean_prices(self, df: pd.DataFrame, method: str = 'ffill', max_missing_pct: float = 0.05) -> pd.DataFrame:
        df_clean = df.copy()
        df_clean = df_clean.dropna(how='all')
        missing_ratio = df_clean.isnull().sum() / len(df_clean)
        cols_to_drop = missing_ratio[missing_ratio > max_missing_pct].index.tolist()
        if cols_to_drop:
            logger.warning(f"Dropping columns missing > {max_missing_pct:.1%}: {cols_to_drop}")
            df_clean = df_clean.drop(columns=cols_to_drop)
        if method == 'ffill':
            df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
        elif method == 'linear':
            df_clean = df_clean.interpolate(method='linear', limit_direction='both')
        elif method == 'drop':
            df_clean = df_clean.dropna()
        else:
            raise ValueError("method must be 'ffill', 'linear', or 'drop'")
        df_clean = df_clean.where(df_clean > 0, np.nan)
        df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
        logger.info(f"Cleaned shape: {df_clean.shape}")
        return df_clean

    def align_and_split(self, df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0):
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio)) if val_ratio > 0 else train_end
        train = df.iloc[:train_end]
        if val_ratio > 0:
            val = df.iloc[train_end:val_end]
            test = df.iloc[val_end:]
            logger.info(f"Split: train {len(train)}, val {len(val)}, test {len(test)}")
            return train, val, test
        else:
            test = df.iloc[train_end:]
            logger.info(f"Split: train {len(train)}, test {len(test)}")
            return train, test