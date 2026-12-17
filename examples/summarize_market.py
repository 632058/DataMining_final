"""Summarize WTI realized variance and OVX by year and compare their co-movement."""

import argparse
from pathlib import Path

import pandas as pd

from wti_forecast.data import read_daily_csv


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, default=ROOT / "data/market.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eda")
    args = parser.parse_args()

    market = read_daily_csv(args.market, ("rv", "ovx"))
    annual = market.groupby(market.index.year.rename("Year")).agg(
        Sessions=("rv", "size"),
        RV_Mean=("rv", "mean"),
        RV_Median=("rv", "median"),
        RV_P95=("rv", lambda values: values.quantile(0.95)),
        OVX_Mean=("ovx", "mean"),
        OVX_Median=("ovx", "median"),
        OVX_P95=("ovx", lambda values: values.quantile(0.95)),
    )

    pairs = {
        "Same session": market[["ovx", "rv"]],
        "Next WTI session": market.assign(rv=market.rv.shift(-1))[["ovx", "rv"]].dropna(),
    }
    correlations = pd.DataFrame([
        {
            "RV_Timing": timing,
            "Sessions": len(pair),
            "Pearson": pair.ovx.corr(pair.rv, method="pearson"),
            "Spearman": pair.ovx.corr(pair.rv, method="spearman"),
        }
        for timing, pair in pairs.items()
    ])

    args.output.mkdir(parents=True, exist_ok=True)
    annual.to_csv(args.output / "annual_market_summary.csv")
    correlations.to_csv(args.output / "ovx_rv_correlations.csv", index=False)
    print(annual.to_string(float_format=lambda value: f"{value:.6g}"))
    print()
    print(correlations.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved tables to {args.output}")


if __name__ == "__main__":
    main()
