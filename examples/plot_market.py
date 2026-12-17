"""Plot daily WTI realized variance and OVX on the oil-session calendar."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wti_forecast.data import read_daily_csv


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, default=ROOT / "data/market.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eda/market.png")
    args = parser.parse_args()

    market = read_daily_csv(args.market, ("rv", "ovx"))
    rolling_rv = market.rv.rolling(22).mean()

    figure, (rv_axis, ovx_axis) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 6), layout="constrained"
    )
    rv_axis.set_yscale("log")
    rv_axis.plot(market.index, market.rv, color="#50799e", alpha=0.45, lw=0.7, label="Daily RV")
    rv_axis.plot(market.index, rolling_rv, color="#173d5c", lw=1.5, label="22-session mean")
    rv_axis.set_ylabel("Realized variance (log scale)")
    rv_axis.legend(loc="upper right", frameon=False)

    ovx_axis.plot(market.index, market.ovx, color="#087d74", lw=1.1)
    ovx_axis.set_ylabel("OVX (index points)")
    ovx_axis.set_xlabel("WTI trading session")
    for axis in (rv_axis, ovx_axis):
        axis.grid(axis="y", alpha=0.2)

    figure.suptitle("WTI realized variance and OVX")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
