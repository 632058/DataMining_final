import argparse
from pathlib import Path

import pandas as pd

from .data import align_graph, load_market
from .evaluation import forecast, summarize


def main():
    parser = argparse.ArgumentParser(description="Reproduce the WTI PC1 + Mean norm forecasts.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--market", type=Path, help="Explicit path to market.csv")
    parser.add_argument("--db", type=Path, help="Run GNN training from this GDELT DuckDB")
    parser.add_argument("--mapping", type=Path, help="Trusted GDELT ID mapping for the DuckDB")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--reference", type=Path, help="Compare the outputs with this reference metrics CSV")
    args = parser.parse_args()
    if (args.db is None) != (args.mapping is None):
        parser.error("--db and --mapping must be supplied together")

    market = load_market(args.market or args.data / "market.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = []
    for seed in (42, 123):
        filename = f"graph_mean_seed_{seed}.csv"
        graph_input = args.data / filename
        if args.db is not None:
            from .replay import replay_graph

            graph_input = args.output / filename
            if graph_input.resolve() == (args.data / filename).resolve():
                parser.error("--output must not overwrite frozen graph inputs in --data")
            graph = replay_graph(args.db, args.mapping, seed)
            graph.to_csv(graph_input)
        mean, dates = align_graph(graph_input, market.index)
        predictions.append(forecast(market, mean, dates, seed))
    daily = pd.concat(predictions, ignore_index=True)
    metrics = summarize(daily)
    if len(daily) != 17_502 or daily.duplicated(["Date", "Seed", "Horizon"]).any():
        raise ValueError("The forecast calendar differs from the reference sample")
    reference = args.reference
    if reference is None and args.db is None:
        reference = Path("reference/metrics.csv")
    if reference is not None:
        keys = ["Period", "Seed", "Horizon"]
        expected = pd.read_csv(reference).set_index(keys).sort_index()
        observed = metrics.set_index(keys).sort_index()
        pd.testing.assert_frame_equal(observed, expected, atol=1e-10, rtol=1e-9)
        print("The reference metrics match.")
    daily.to_csv(args.output / "predictions.csv", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    print(f"Wrote {len(daily):,} forecasts to {args.output}.")


if __name__ == "__main__":
    main()
