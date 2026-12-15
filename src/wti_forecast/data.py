from pathlib import Path

import numpy as np
import pandas as pd


HORIZONS = {"1D": 1, "1W": 5, "2W": 10, "3W": 15, "1M": 22}
MARKET_COLUMNS = ("log_rv_day", "log_rv_week", "log_rv_month", "log_ovx")
MEAN_COLUMNS = tuple(f"mean_{i}" for i in range(32))
TRAIN_START = pd.Timestamp("2018-04-05")
EVALUATION_END = pd.Timestamp("2026-03-30")
LOG_EPSILON = 1e-10


def read_daily_csv(path: Path, columns):
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Expected unique, ascending dates in {path}")
    missing = [name for name in columns if name not in frame]
    if missing:
        raise ValueError(f"{path} is missing required columns {', '.join(missing)}")
    values = frame[list(columns)]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"Non-finite input in {path}")
    return values


def load_market(path: Path):
    market = read_daily_csv(path, ("rv", "ovx"))
    if (market < 0).any().any():
        raise ValueError("RV and OVX must be nonnegative")
    rv = market.rv
    frame = pd.DataFrame({
        "log_rv_day": np.log(rv + LOG_EPSILON),
        "log_rv_week": np.log(rv.rolling(5).mean() + LOG_EPSILON),
        "log_rv_month": np.log(rv.rolling(22).mean() + LOG_EPSILON),
        "log_ovx": np.log(market.ovx + LOG_EPSILON),
    })
    for name, horizon in HORIZONS.items():
        window = pd.api.indexers.FixedForwardWindowIndexer(window_size=horizon)
        frame[name] = rv.shift(-1).rolling(window=window).mean()
    return frame


def align_graph(path: Path, market_dates):
    graph = read_daily_csv(path, MEAN_COLUMNS)
    as_of = graph.index.searchsorted(market_dates, side="right") - 1
    # Select the latest snapshot available at the preceding oil session.
    positions = np.r_[-1, as_of[:-1]]
    valid = positions >= 0
    means = np.full((len(market_dates), len(MEAN_COLUMNS)), np.nan)
    graph_dates = np.full(len(market_dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    means[valid] = graph.to_numpy()[positions[valid]]
    graph_dates[valid] = graph.index.to_numpy()[positions[valid]]
    return means, graph_dates
