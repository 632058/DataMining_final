"""Explore dated, directed GDELT snapshots using the training relation filter."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wti_forecast.graph_data import GraphData


ROOT = Path(__file__).resolve().parents[1]


def load_graph_statistics(graph, month):
    dates = pd.DataFrame(graph.dates, columns=["date", "time_idx"])
    month_ids = dates.loc[dates.date.dt.to_period("M") == month, "time_idx"].tolist()
    if not month_ids:
        raise ValueError(f"No graph snapshots in {month}")
    with graph.connect() as connection:
        relation_ids = sorted(graph.relation_ids)
        daily = connection.execute("""
            WITH pairs AS (
                SELECT time_idx, src_id, dst_id, count(*) AS rows,
                       sum(greatest(round(exp(log_weight) - 1), 0)) AS events
                FROM training_ready_data WHERE rel_id = ANY(?) GROUP BY time_idx, src_id, dst_id
            )
            SELECT time_idx, sum(rows)::BIGINT AS relation_edges,
                   count(*) FILTER (WHERE src_id <> dst_id) AS directed_pairs,
                   list_unique(flatten(list([src_id, dst_id]))) AS active_entities,
                   sum(rows) FILTER (WHERE src_id = dst_id)::BIGINT AS self_loop_edges,
                   sum(events)::BIGINT AS event_count
            FROM pairs GROUP BY time_idx ORDER BY time_idx
        """, [relation_ids]).df()
        relations = connection.execute("""
            SELECT rel_id, count(*) AS relation_edges,
                   sum(greatest(round(exp(log_weight) - 1), 0))::BIGINT AS event_count
            FROM training_ready_data WHERE rel_id = ANY(?) GROUP BY rel_id
        """, [relation_ids]).df()
        pairs = connection.execute("""
            SELECT src_id, dst_id, count(*) AS relation_edges,
                   count(DISTINCT time_idx) AS active_days
            FROM training_ready_data
            WHERE time_idx = ANY(?) AND rel_id = ANY(?) AND src_id <> dst_id
            GROUP BY src_id, dst_id ORDER BY relation_edges DESC, src_id, dst_id
        """, [month_ids, relation_ids]).df()
    daily = dates.merge(daily, on="time_idx", how="inner", validate="one_to_one")
    daily["self_loop_edges"] = daily.self_loop_edges.fillna(0).astype("int64")
    possible_pairs = daily.active_entities * (daily.active_entities - 1)
    daily["density"] = daily.directed_pairs.div(possible_pairs.where(possible_pairs > 0))
    annual = daily.groupby(daily.date.dt.year.rename("year")).agg(
        snapshots=("date", "size"),
        median_active_entities=("active_entities", "median"),
        median_relation_edges=("relation_edges", "median"),
        median_directed_pairs=("directed_pairs", "median"),
        median_density=("density", "median"),
        relation_edges=("relation_edges", "sum"),
        self_loop_edges=("self_loop_edges", "sum"),
        event_count=("event_count", "sum"),
    )
    relations["relation_code"] = graph.relation_labels[relations.rel_id]
    roots = relations.groupby(relations.relation_code.str[:2].rename("root_code")).agg(
        relation_edges=("relation_edges", "sum"), event_count=("event_count", "sum")
    ).sort_values("relation_edges", ascending=False)
    pairs["source"] = graph.entity_labels[pairs.src_id]
    pairs["target"] = graph.entity_labels[pairs.dst_id]
    return daily, annual, roots, pairs[["source", "target", "relation_edges", "active_days"]]


def plot_graph_activity(daily, output):
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 6), layout="constrained")
    for axis, column, label, color in zip(
        axes, ("active_entities", "directed_pairs"),
        ("Active entities", "Directed pairs (excluding self-loops)"), ("#176a70", "#365492")
    ):
        axis.plot(daily.date, daily[column], color=color, alpha=0.22, lw=0.75)
        axis.plot(daily.date, daily[column].rolling(22, min_periods=1).median(),
                  color=color, lw=1.5, label="22-snapshot trailing median")
        axis.set_ylabel(label)
        axis.legend(frameon=False, loc="upper left")
        axis.grid(axis="y", alpha=0.2)
    axes[-1].set_xlabel("GDELT snapshot date")
    figure.suptitle("Daily GDELT graph activity")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_pair_matrix(pairs, month, output):
    if pairs.empty:
        return
    incident = pd.concat([
        pairs.groupby("source").relation_edges.sum(),
        pairs.groupby("target").relation_edges.sum(),
    ]).groupby(level=0).sum()
    entities = incident.nlargest(8).index
    matrix = pairs.pivot(index="source", columns="target", values="relation_edges")
    matrix = matrix.reindex(index=entities, columns=entities).fillna(0)
    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(entities)), entities)
    axis.set_yticks(range(len(entities)), entities)
    axis.set_xlabel("Target entity")
    axis.set_ylabel("Source entity")
    axis.set_title(f"GDELT directed relations in {month}")
    for (row, column), value in np.ndenumerate(matrix.to_numpy()):
        if value:
            axis.text(column, row, f"{value:,.0f}", ha="center", va="center",
                      color="white" if value > image.norm.vmax * 0.55 else "#1b2d42")
    figure.colorbar(image, ax=axis, label="Relation-edge rows across snapshots")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path,
                        default=ROOT / "inputs/gdelt_daily_bilateral_by_eventcode_add.duckdb")
    parser.add_argument("--mapping", type=Path, default=ROOT / "data/gdelt_mappings.pkl")
    parser.add_argument("--month", type=lambda value: pd.Period(value, freq="M"), default="2020-04")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eda/tkg")
    args = parser.parse_args()

    graph = GraphData(args.db, args.mapping)
    daily, annual, roots, pairs = load_graph_statistics(graph, args.month)
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "daily_graph.csv", index=False)
    annual.to_csv(args.output / "annual_graph.csv")
    roots.to_csv(args.output / "relation_roots.csv")
    pairs.to_csv(args.output / f"directed_pairs_{args.month}.csv", index=False)
    plot_graph_activity(daily, args.output / "graph_activity.png")
    plot_pair_matrix(pairs, args.month, args.output / f"pair_matrix_{args.month}.png")
    print(annual.round(4).to_string())
    print(f"\nLeading directed pairs in {args.month}")
    print(pairs.head().to_string(index=False))
    print(f"\nSaved figures and tables to {args.output}")


if __name__ == "__main__":
    main()
