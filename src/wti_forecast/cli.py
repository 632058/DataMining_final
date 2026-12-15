import argparse
from pathlib import Path

import pandas as pd

from .data import align_graph, load_market
from .evaluation import forecast, summarize


def main():
    parser = argparse.ArgumentParser(description="Reproduce the WTI PC1 + Mean norm forecasts.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--reference", type=Path, default=Path("reference/metrics.csv"))
    args = parser.parse_args()

    market = load_market(args.data / "market.csv")
    predictions = []
    for seed in (42, 123):
        mean, dates = align_graph(args.data / f"graph_mean_seed_{seed}.csv", market.index)
        predictions.append(forecast(market, mean, dates, seed))
    daily = pd.concat(predictions, ignore_index=True)
    metrics = summarize(daily)
    if len(daily) != 17_502 or daily.duplicated(["Date", "Seed", "Horizon"]).any():
        raise ValueError("The forecast calendar differs from the reference sample")
    keys = ["Period", "Seed", "Horizon"]
    expected = pd.read_csv(args.reference).set_index(keys).sort_index()
    observed = metrics.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(observed, expected, atol=1e-10, rtol=1e-9)
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "predictions.csv", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    print(f"Verified all {len(daily):,} forecasts against the reference metrics.")


if __name__ == "__main__":
    main()
