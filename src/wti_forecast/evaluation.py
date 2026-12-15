import numpy as np
import pandas as pd
from scipy.stats import t

from .data import EVALUATION_END, HORIZONS, LOG_EPSILON, MARKET_COLUMNS, TRAIN_START
from .model import graph_features, ridge_forecast, standardize


BASELINE = "Baseline"
WITH_GRAPH_FEATURES = "With_Graph_Features"
MIN_TRAIN = 250


def forecast(market, means, graph_dates, seed):
    start = market.index.get_loc(TRAIN_START)
    market_values = market[list(MARKET_COLUMNS)].to_numpy()
    if not np.isfinite(market_values[start:]).all() or not np.isfinite(means[start:]).all():
        raise ValueError("Missing inputs after the fixed training start")
    if not (graph_dates[start:] < market.index.to_numpy()[start:]).all():
        raise ValueError("A graph snapshot is missing or is dated too late")
    records = []
    for name, horizon in HORIZONS.items():
        target = market[name].to_numpy()
        first = start + MIN_TRAIN + horizon - 1
        for pos in range(first, len(market) - horizon):
            date = market.index[pos]
            if date > EVALUATION_END:
                break
            # The label for the training row at pos-horizon matures at pos.
            stop = pos - horizon + 1
            train = slice(start, stop)
            labels = np.log(target[train] + LOG_EPSILON)
            x, xt = standardize(market_values[train], market_values[pos])
            g, gt = graph_features(means[train], means[pos])
            records.append({
                "Date": date, "Seed": seed, "Horizon": name, "Actual": target[pos],
                "Train_N": stop - start, "Graph_Date": graph_dates[pos],
                "Last_Training_Origin": market.index[stop - 1],
                "Target_Start": market.index[pos + 1], "Target_End": market.index[pos + horizon],
                BASELINE: ridge_forecast(x, labels, xt),
                WITH_GRAPH_FEATURES: ridge_forecast(np.column_stack((x, g)), labels, np.r_[xt, gt]),
            })
    return pd.DataFrame(records)


def qlike(actual, prediction):
    ratio = np.maximum(actual, 1e-6) / np.maximum(prediction, 1e-6)
    return ratio - np.log(ratio) - 1


def one_sided_hln(difference, horizon):
    n = len(difference)
    lag = max(5, horizon - 1)
    if n <= max(lag, horizon):
        return np.nan
    centered = difference - difference.mean()
    variance = centered @ centered
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * (centered[k:] @ centered[:-k])
    if variance <= 0:
        return np.nan
    correction = np.sqrt((n - horizon) * (n - horizon + 1)) / n
    statistic = difference.mean() / np.sqrt(variance / (n * (n - 1))) * correction
    return float(t.cdf(statistic, df=n - 1))


def summarize(predictions):
    rows = []
    for prefix, daily in predictions.groupby(["Seed", "Horizon"], sort=False):
        seed, horizon = prefix
        for period, sample in (
            ("OOS", daily),
            ("2020", daily.loc[daily.Date.dt.year.eq(2020)]),
            ("ex2020", daily.loc[~daily.Date.dt.year.eq(2020)]),
        ):
            baseline = qlike(sample.Actual.to_numpy(), sample[BASELINE].to_numpy())
            graph = qlike(sample.Actual.to_numpy(), sample[WITH_GRAPH_FEATURES].to_numpy())
            rows.append({
                "Period": period, "Seed": seed, "Horizon": horizon, "N": len(sample),
                "Baseline_QLIKE": baseline.mean(), "With_Graph_Features_QLIKE": graph.mean(),
                "Improvement_Pct": 100 * (1 - graph.mean() / baseline.mean()),
                "HLN_P": one_sided_hln(graph - baseline, HORIZONS[horizon]) if period != "ex2020" else np.nan,
            })
    return pd.DataFrame(rows)
