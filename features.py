"""Load TSLA OHLCV data, engineer features, build next-day log-return target, chronological splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from config import DATA_PATH, TRAIN_FRAC, VAL_FRAC


@dataclass
class SplitIndices:
    train: slice
    val: slice
    test: slice


def load_raw(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or DATA_PATH
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    return df


def build_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Features use information up to day t; target is log(C_{t+1} / C_t) on Adj Close."""
    price = df["Adj Close"].astype(float)
    vol = df["Volume"].astype(float)

    log_ret = np.log(price / price.shift(1))

    out = pd.DataFrame(index=df.index)
    for lag in range(1, 6):
        out[f"log_ret_lag{lag}"] = log_ret.shift(lag)

    out["vol_over_price"] = vol / price.replace(0, np.nan)
    for lag in range(1, 4):
        out[f"vol_over_price_lag{lag}"] = out["vol_over_price"].shift(lag)

    for w in (5, 10, 20):
        out[f"roll_mean_logret_{w}"] = log_ret.rolling(w, min_periods=w).mean()
        out[f"roll_std_logret_{w}"] = log_ret.rolling(w, min_periods=w).std()

    out["dow"] = df["Date"].dt.dayofweek.astype(float)

    y = np.log(price.shift(-1) / price)
    out = out.replace([np.inf, -np.inf], np.nan)
    mask = out.notna().all(axis=1) & y.notna()
    X = out.loc[mask].astype(float)
    y_clean = y.loc[mask].astype(float)
    return X, y_clean


def chronological_split_indices(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return integer index arrays for train, val, test in time order."""
    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))
    idx = np.arange(n)
    return idx[:train_end], idx[train_end:val_end], idx[val_end:]


def load_dataset(csv_path: Path | None = None) -> Tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns X, y, train_idx, val_idx, test_idx aligned to the filtered feature matrix rows.
    """
    df = load_raw(csv_path)
    X, y = build_features_and_target(df)
    n = len(X)
    train_idx, val_idx, test_idx = chronological_split_indices(n)
    return X, y, train_idx, val_idx, test_idx
