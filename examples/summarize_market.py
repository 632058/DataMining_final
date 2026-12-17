"""Explore WTI realized variance, OVX and two event-day market windows."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

from wti_forecast.data import read_daily_csv


ROOT = Path(__file__).resolve().parents[1]
EVENTS = {
    "2020-01-08": "Iran strikes bases in Iraq",
    "2022-02-24": "Russia invades Ukraine",
}
HORIZONS = {0: "Same session", 1: "Next session", 5: "Next 5 mean", 22: "Next 22 mean"}
INK = "#142e35"
MUTED = "#465f68"
TEAL = "#007976"
BLUE = "#4565a0"
AMBER = "#b5632e"
PAPER = "#f7f9f7"


def annual_market_summary(market):
    annual = market.groupby(market.index.year.rename("Year")).agg(
        Sessions=("rv", "size"),
        RV_Mean=("rv", "mean"),
        RV_Median=("rv", "median"),
        RV_P95=("rv", lambda values: values.quantile(0.95)),
        RV_Total=("rv", "sum"),
        OVX_Mean=("ovx", "mean"),
        OVX_Median=("ovx", "median"),
        OVX_P95=("ovx", lambda values: values.quantile(0.95)),
    )
    annual["RV_Share"] = annual.RV_Total / annual.RV_Total.sum()
    return annual


def forward_rv(rv, horizon):
    if horizon == 0:
        return rv
    window = pd.api.indexers.FixedForwardWindowIndexer(window_size=horizon)
    return rv.shift(-1).rolling(window=window).mean()


def market_correlations(market):
    dates = market.index.to_series()
    start = dates.shift(21)
    trailing = market.rv.rolling(22).mean()
    results = []
    for horizon, timing in HORIZONS.items():
        end = dates.shift(-horizon)
        pairs = pd.DataFrame({
            "OVX": market.ovx,
            "Trailing22RV": trailing,
            "RV": forward_rv(market.rv, horizon),
            "Start": start,
            "End": end,
        }).dropna()
        # Start is the oldest session used by the trailing RV comparator.
        # End is the last target session, including all intermediate observations.
        groups = {
            "Full sample": pairs,
            "Exclude 2020": pairs.loc[
                pairs.End.lt("2020-01-01") | pairs.Start.ge("2021-01-01")
            ],
            "2020 only": pairs.loc[
                pairs.Start.ge("2020-01-01") & pairs.End.lt("2021-01-01")
            ],
        }
        for group, sample in groups.items():
            for signal in ("OVX", "Trailing22RV"):
                results.append({
                    "Sample": group,
                    "Signal": signal,
                    "Target": timing,
                    "Horizon": horizon,
                    "Sessions": len(sample),
                    "Pearson": sample[signal].corr(sample.RV, method="pearson"),
                    "Spearman": sample[signal].corr(sample.RV, method="spearman"),
                })
    return pd.DataFrame(results)


def event_study(market, events):
    five_ahead = forward_rv(market.rv, 5)
    rows = []
    windows = {}
    for day in events:
        if day not in market.index or market.index.get_loc(day) < 20:
            print(f"Skipped {day.date()}: requires that WTI session and 20 preceding sessions.")
            continue
        index = market.index.get_loc(day)
        prior = market.iloc[index - 20:index]
        base = prior.median()
        nonzero_base = base.where(base.ne(0))
        normalized = market.iloc[index - 10:index + 11].div(nonzero_base)
        normalized.index = range(-10, len(normalized) - 10)
        windows[day] = normalized
        rows.append({
            "Date": day.date(),
            "Event": EVENTS.get(str(day.date()), "Selected session"),
            "RV": market.at[day, "rv"],
            "RV_Prior20_Median": base.rv,
            "RV_Multiple": normalized.at[0, "rv"],
            "OVX": market.at[day, "ovx"],
            "OVX_Prior20_Median": base.ovx,
            "OVX_Multiple": normalized.at[0, "ovx"],
            "Next5_RV_Mean": five_ahead.at[day],
            "Next5_RV_Multiple": five_ahead.at[day] / nonzero_base.rv,
        })
    columns = [
        "Date", "Event", "RV", "RV_Prior20_Median", "RV_Multiple", "OVX",
        "OVX_Prior20_Median", "OVX_Multiple", "Next5_RV_Mean", "Next5_RV_Multiple",
    ]
    return pd.DataFrame(rows, columns=columns), windows


def setup_figure(title, subtitle, rows=1, columns=1, *, size=(12, 6), sharex=False, sharey=False):
    figure, axes = plt.subplots(rows, columns, figsize=size, sharex=sharex, sharey=sharey,
                                squeeze=False)
    figure.set_facecolor(PAPER)
    figure.subplots_adjust(top=0.77, bottom=0.14, left=0.09, right=0.96, wspace=0.26, hspace=0.32)
    figure.text(0.09, 0.935, title, fontsize=22, weight="bold", color=INK)
    figure.text(0.09, 0.873, subtitle, fontsize=11, color=MUTED)
    for axis in axes.flat:
        axis.set_facecolor(PAPER)
        axis.grid(axis="y", color="#dce7e3", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#b8cbca")
        axis.tick_params(colors=MUTED, length=0, pad=5)
    return figure, axes.flat


def save_figure(figure, path):
    figure.savefig(path, dpi=170, facecolor=PAPER, bbox_inches="tight", pad_inches=0.25)
    plt.close(figure)


def plot_market_history(market, events, path):
    figure, (rv_axis, ovx_axis) = setup_figure(
        "WTI variance and oil-option volatility",
        "WTI trading sessions  /  Daily realized variance and the OVX close",
        rows=2, size=(12, 7.4), sharex=True,
    )
    rv_axis.set_yscale("log")
    rv = market.rv.where(market.rv.gt(0))
    trend = market.rv.rolling(22).mean()
    rv_axis.plot(market.index, rv, color=BLUE, alpha=0.27, lw=0.8, label="Daily RV")
    rv_axis.plot(market.index, trend.where(trend.gt(0)), color=BLUE, lw=1.45,
                 label="22-session mean")
    rv_axis.set_ylabel("Realized variance (log scale)", color=INK)
    rv_axis.legend(loc="upper right", frameon=False, fontsize=9)
    ovx_axis.plot(market.index, market.ovx, color=TEAL, lw=1.3)
    ovx_axis.set_ylabel("OVX (index points)", color=INK)
    ovx_axis.xaxis.set_major_locator(mdates.YearLocator())
    ovx_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for number, day in enumerate(events, start=1):
        for axis in (rv_axis, ovx_axis):
            axis.axvline(day, color=AMBER, lw=1.1, linestyle="--")
        rv_axis.annotate(str(number), (day, 1.015), xycoords=("data", "axes fraction"),
                         ha="center", color=AMBER, weight="bold")
    if events:
        labels = [f"{number}  {day.date()}" for number, day in enumerate(events, start=1)]
        figure.text(0.09, 0.045, "Event sessions   " + "   /   ".join(labels),
                    fontsize=10, color=MUTED)
    save_figure(figure, path)


def plot_market_correlations(correlations, path):
    figure, axes = setup_figure(
        "How far does the volatility signal carry?",
        "Spearman correlation on matched dates  /  OVX versus trailing 22-session RV",
        columns=2, size=(12, 5.6), sharey=True,
    )
    styles = (("OVX", "OVX close", TEAL), ("Trailing22RV", "Trailing 22-session RV", BLUE))
    shown = correlations.loc[correlations.Sample.ne("2020 only"), "Spearman"].dropna()
    limits = (-1, 1) if shown.empty else (max(-1, shown.min() - 0.10), min(1, shown.max() + 0.10))
    for axis, sample in zip(axes, ("Full sample", "Exclude 2020")):
        selected = correlations.loc[correlations.Sample.eq(sample)]
        for signal, label, color in styles:
            points = selected.loc[selected.Signal.eq(signal)]
            axis.plot(range(len(HORIZONS)), points.Spearman, marker="o", ms=6, lw=2.1,
                      color=color, label=label)
            for x, rho in enumerate(points.Spearman):
                if pd.notna(rho):
                    dy = 9 if signal == "OVX" else -16
                    axis.annotate(f"{rho:.2f}", (x, rho), (0, dy), textcoords="offset points",
                                  ha="center", color=color, fontsize=9)
        axis.axhline(0, color="#b8cbca", lw=0.8)
        axis.set_title(sample, loc="left", color=INK, fontweight="bold", pad=12)
        axis.set_xticks(range(len(HORIZONS)), ["Same", "Next 1", "Next 5", "Next 22"])
        axis.set_ylim(*limits)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_xlabel("Target RV window (WTI sessions)", color=MUTED)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, -0.02),
                  ncol=2, frameon=False, labelcolor=INK)
    save_figure(figure, path)


def plot_event_windows(windows, path):
    if not windows:
        return
    figure, axes = setup_figure(
        "Volatility around the selected events",
        "Each series is divided by its own median over the 20 preceding WTI sessions.",
        rows=len(windows), size=(12, 4 + 2.2 * len(windows)), sharex=True, sharey=True,
    )
    for axis, (day, window) in zip(axes, windows.items()):
        axis.axhline(1, color="#82979d", lw=0.9, linestyle=":")
        axis.axvline(0, color=AMBER, lw=1.0, linestyle="--")
        axis.plot(window.index, window.rv, color=BLUE, marker="o", ms=3, lw=1.55, label="Daily RV")
        axis.plot(window.index, window.ovx, color=TEAL, marker="o", ms=3, lw=1.55, label="OVX")
        label = EVENTS.get(str(day.date()), "Selected session")
        axis.set_title(f"{day.date()}  /  {label}", loc="left", color=INK, fontweight="bold")
        axis.set_ylabel("Multiple of prior median", color=MUTED)
        axis.set_yscale("symlog", base=2, linthresh=1)
        axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}×"))
    figure.axes[0].legend(loc="upper left", frameon=False, ncol=2, labelcolor=INK)
    figure.axes[-1].set_xlabel("WTI session relative to the event", color=MUTED)
    figure.axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    save_figure(figure, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, default=ROOT / "data/market.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eda/finance")
    parser.add_argument("--event", type=pd.Timestamp, action="append", metavar="YYYY-MM-DD",
                        help="WTI session to compare with its preceding 20 sessions; may be repeated")
    args = parser.parse_args()

    market = read_daily_csv(args.market, ("rv", "ovx"))
    if market.empty or (market < 0).any().any():
        raise ValueError("Expected nonempty, nonnegative RV and OVX series")
    events = sorted(set(args.event or map(pd.Timestamp, EVENTS)))
    annual = annual_market_summary(market)
    correlations = market_correlations(market)
    study, windows = event_study(market, events)

    args.output.mkdir(parents=True, exist_ok=True)
    annual.to_csv(args.output / "annual_market_summary.csv")
    correlations.to_csv(args.output / "ovx_rv_correlations.csv", index=False)
    study.to_csv(args.output / "event_market_summary.csv", index=False)
    plot_market_history(market, windows, args.output / "market_history.png")
    plot_market_correlations(correlations, args.output / "volatility_correlations.png")
    plot_event_windows(windows, args.output / "event_market_windows.png")

    print(annual.to_string(float_format=lambda value: f"{value:.6g}"))
    print()
    print(correlations.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print()
    print(study.to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    print(f"\nSaved figures and tables to {args.output}")


if __name__ == "__main__":
    main()
