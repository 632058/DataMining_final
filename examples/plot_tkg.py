"""Explore dated, directed GDELT snapshots using the training relation filter."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from wti_forecast.graph_data import GraphData


ROOT = Path(__file__).resolve().parents[1]


def load_graph_statistics(graph, period):
    dates = pd.DataFrame(graph.dates, columns=["date", "time_idx"])
    selected = dates.date.dt.to_period(period.freqstr) == period
    selected_ids = dates.loc[selected, "time_idx"].tolist()
    if not selected_ids:
        raise ValueError(f"No graph snapshots in {period}")
    previous_ids = dates.loc[dates.date < period.start_time, "time_idx"].tail(20).tolist()
    with graph.connect() as connection:
        relation_ids = sorted(graph.relation_ids)
        fight_ids = [i for i in relation_ids if str(graph.relation_labels[i]).startswith("19")]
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
                   count(DISTINCT time_idx) AS active_days,
                   sum(greatest(round(exp(log_weight) - 1), 0))::BIGINT AS event_count,
                   coalesce(sum(greatest(round(exp(log_weight) - 1), 0))
                            FILTER (WHERE rel_id = ANY(?)), 0)::BIGINT AS fight_events
            FROM training_ready_data
            WHERE time_idx = ANY(?) AND rel_id = ANY(?) AND src_id <> dst_id
            GROUP BY src_id, dst_id ORDER BY relation_edges DESC, src_id, dst_id
        """, [fight_ids, selected_ids, relation_ids]).df()
        if period.freqstr == "D" and previous_ids:
            history = connection.execute("""
                SELECT time_idx, src_id, dst_id,
                       sum(greatest(round(exp(log_weight) - 1), 0))::BIGINT AS event_count
                FROM training_ready_data
                WHERE time_idx = ANY(?) AND rel_id = ANY(?) AND src_id <> dst_id
                GROUP BY time_idx, src_id, dst_id
            """, [previous_ids, relation_ids]).df()
            baseline = (history.pivot(index=["src_id", "dst_id"], columns="time_idx",
                                      values="event_count")
                        .reindex(columns=previous_ids).fillna(0).median(axis=1))
            pairs = pairs.join(baseline.rename("prior_median"), on=["src_id", "dst_id"])
            pairs["prior_median"] = pairs.prior_median.fillna(0)
            pairs["prior_snapshots"] = len(previous_ids)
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
    columns = ["source", "target", "relation_edges", "active_days", "event_count", "fight_events"]
    if "prior_median" in pairs:
        columns.extend(["prior_median", "prior_snapshots"])
    return daily, annual, roots, pairs[columns]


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


WORLD = Path(__file__).with_name("assets") / "world_110m.geojson"
BG = "#101f30"
INK = "#f3f7fa"
MUTED = "#a3bdcb"
GRID = "#284355"
TEAL = "#59dfc5"
AMBER = "#ffbe73"
MAP_COLORS = LinearSegmentedColormap.from_list("map", ["#1b4156", "#1b867f", "#86e8cc"])
HEAT_COLORS = LinearSegmentedColormap.from_list("matrix", ["#192d41", "#1a596e", "#269b94", "#a8f1d5"])


def new_figure(size, title, subtitle, source):
    figure = plt.figure(figsize=size, facecolor=BG)
    figure.text(0.052, 0.93, title, color=INK, fontsize=23, weight="bold")
    figure.text(0.053, 0.875, subtitle, color=MUTED, fontsize=11)
    figure.text(0.053, 0.046, source, color=MUTED, fontsize=9)
    return figure


def incident_counts(pairs):
    return (pairs.groupby("source").weight.sum()
            .add(pairs.groupby("target").weight.sum(), fill_value=0)
            .sort_values(ascending=False, kind="stable"))


def color_key(figure, extent, cmap, norm, label):
    axis = figure.add_axes(extent)
    key = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                          cax=axis, orientation="horizontal")
    key.outline.set_visible(False)
    key.locator = MaxNLocator(nbins=4, integer=True)
    key.update_ticks()
    key.ax.tick_params(colors=MUTED, length=0, labelsize=9)
    key.set_label(label, color=MUTED, fontsize=9, labelpad=5)
    return key


def plot_world_map(pairs, period, output, unit):
    features = json.loads(WORLD.read_text(encoding="utf-8"))["features"]
    anchors = {f["properties"]["code"]: f["properties"]["anchor"] for f in features}
    counts = incident_counts(pairs)
    shown = counts.loc[counts.index.intersection(anchors)]
    norm = PowerNorm(gamma=0.55, vmin=0, vmax=max(1, shown.max()) if len(shown) else 1)
    mapped_pairs = pairs.loc[pairs.source.isin(anchors) & pairs.target.isin(anchors)]
    dyads, _ = ranked_dyads(mapped_pairs, 6)
    figure = new_figure((12, 7), f"Where GDELT links concentrate  /  {period}",
                        "Shading shows country activity. Amber lines connect the strongest mapped pairs.",
                        "GDELT training snapshots  ·  Boundaries from Natural Earth 1:110m")
    axis = figure.add_axes([0.043, 0.18, 0.91, 0.66])
    axis.set_facecolor(BG)
    axis.set(xlim=(-180, 180), ylim=(-59, 85), aspect="equal")
    axis.axis("off")
    for latitude in (-30, 0, 30, 60):
        axis.axhline(latitude, color=GRID, lw=0.55, zorder=0)
    for longitude in (-120, -60, 0, 60, 120):
        axis.axvline(longitude, color=GRID, lw=0.55, zorder=0)
    polygons = []
    fills = []
    holes = []
    for feature in features:
        code = feature["properties"]["code"]
        color = MAP_COLORS(norm(shown[code])) if code in shown.index else "#253a4a"
        for outer, *interiors in feature["geometry"]["coordinates"]:
            polygons.append(outer)
            fills.append(color)
            holes.extend(interiors)
    axis.add_collection(PolyCollection(polygons, facecolors=fills,
                                      edgecolors=BG, linewidths=0.34))
    axis.add_collection(PolyCollection(holes, facecolors=BG, edgecolors=BG, linewidths=0.2))
    for left, right in dyads:
        start, end = sorted((anchors[left], anchors[right]))
        midpoint = (np.asarray(start) + end) / 2
        midpoint[1] = min(83, midpoint[1] + min(36, (end[0] - start[0]) * 0.34 + 4))
        t = np.linspace(0, 1, 100)[:, None]
        curve = (1 - t) ** 2 * start + 2 * (1 - t) * t * midpoint + t**2 * end
        axis.plot(*curve.T, color=AMBER, lw=1.25, alpha=0.8, zorder=3)
    for code in sorted({code for dyad in dyads for code in dyad}):
        axis.scatter(*anchors[code], s=22, c=AMBER, edgecolors=BG, linewidths=0.55, zorder=4)
    offsets = {"USA":(-12,-15), "GBR":(-17,10), "FRA":(-15,-12), "DEU":(12,10),
               "ISR":(-17,-10), "PSE":(15,10), "IRN":(12,-12), "CHN":(10,-12)}
    for code in shown.head(8).index:
        anchor = anchors[code]
        dx, dy = offsets.get(code, (7, 7))
        axis.scatter(*anchor, s=15, c=INK, edgecolors=BG, linewidths=0.55, zorder=4)
        axis.annotate(code, anchor, (dx, dy), textcoords="offset points", color=INK,
                      fontsize=9, weight="bold", zorder=5,
                      ha="left" if dx > 0 else "right", va="center",
                      path_effects=[effects.withStroke(linewidth=2.2, foreground=BG)])
    color_key(figure, [0.056, 0.127, 0.33, 0.018], MAP_COLORS, norm,
              f"Incoming + outgoing {unit}")
    if len(shown):
        figure.text(0.94, 0.116, "  ·  ".join(f"{k} {v:,.0f}" for k, v in shown.head(3).items()),
                    ha="right", color=INK, fontsize=10, weight="bold")
    figure.savefig(output, dpi=180, facecolor=BG)
    plt.close(figure)


def ranked_dyads(pairs, limit):
    endpoints = np.sort(pairs[["source", "target"]].to_numpy(dtype=str), axis=1)
    ranked = pairs.assign(left=endpoints[:, 0], right=endpoints[:, 1])
    totals = (ranked.groupby(["left", "right"]).weight.sum()
              .nlargest(limit).index)
    edges = {(row.source, row.target): row.weight
             for row in ranked.itertuples() if (row.left, row.right) in totals}
    return list(totals), edges


def network_positions(dyads, counts):
    adjacency = {name: set() for pair in dyads for name in pair}
    for left, right in dyads:
        adjacency[left].add(right)
        adjacency[right].add(left)
    pending = sorted(adjacency, key=lambda name: (-len(adjacency[name]), -counts[name], name))
    components = []
    while pending:
        component = {pending[0]}
        frontier = list(component)
        while frontier:
            new_nodes = adjacency[frontier.pop()] - component
            component.update(new_nodes)
            frontier.extend(sorted(new_nodes))
        components.append([name for name in pending if name in component])
        pending = [name for name in pending if name not in component]
    positions = {}
    widths = np.sqrt([len(group) for group in components])
    widths = 2.1 * widths / widths.sum()
    left = 0
    for group, width in zip(components, widths):
        center = left + width / 2
        if len(group) == 2:
            for name, side in zip(group, [-1, 1]):
                positions[name] = (center + side * width * 0.31, 0)
        else:
            positions[group[0]] = (center, 0)
            for i, name in enumerate(group[1:]):
                angle = (i + 0.55) * 2 * np.pi / (len(group) - 1)
                positions[name] = (center + width * 0.38 * np.cos(angle), 0.36 * np.sin(angle))
        left += width
    return positions


def plot_directed_network(pairs, period, output, unit):
    if pairs.empty:
        return
    dyads, edges = ranked_dyads(pairs, 6)
    counts = incident_counts(pairs)
    positions = network_positions(dyads, counts)
    figure = new_figure((12, 6.5), f"Strongest directed connections  /  {period}",
                        f"{len(dyads)} leading pairs by combined volume, with each direction shown separately.",
                        "GDELT training snapshots  ·  Counts exclude self-loops")
    axis = figure.add_axes([0.06, 0.185, 0.88, 0.635])
    axis.set(xlim=(-0.08, 2.18), ylim=(-0.49, 0.49), aspect="equal")
    axis.axis("off")
    for (source, target), value in sorted(edges.items(), key=lambda edge: edge[1]):
        start = np.array(positions[source])
        end = np.array(positions[target])
        bend = 0.21
        color = TEAL if value >= edges.get((target, source), 0) else AMBER
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                      shrinkA=16, shrinkB=16, linewidth=0.7 + 3.7 * value / max(edges.values()),
                                      color=color, alpha=0.88, connectionstyle=f"arc3,rad={bend}"))
        dx, dy = end - start
        label = (start + end) / 2 + np.array([dy, -dx]) * (bend * 0.64)
        axis.text(*label, f"{value:,}", ha="center", va="center", color=color,
                  weight="bold", fontsize=10,
                  bbox=dict(facecolor=BG, edgecolor="none", alpha=0.95, pad=2))
    for name, point in positions.items():
        axis.scatter(*point, s=840, color="#203b50", edgecolors="#89b5c4", lw=1.1, zorder=4)
        axis.text(*point, name, color=INK, fontsize=7.5 if name.startswith("_") else 10,
                  ha="center", va="center", weight="bold", zorder=5)
    figure.text(0.055, 0.115, "Higher direction within pair", color=TEAL, fontsize=10, weight="bold")
    figure.text(0.29, 0.115, "Lower direction within pair", color=AMBER, fontsize=10, weight="bold")
    figure.text(0.945, 0.115, f"Arrows point to the target. Values count {unit}.",
                color=MUTED, fontsize=10, ha="right")
    figure.savefig(output, dpi=180, facecolor=BG)
    plt.close(figure)


def plot_pair_matrix(pairs, period, output, unit):
    if pairs.empty:
        return
    dyads, _ = ranked_dyads(pairs, 6)
    routed = {name for pair in dyads for name in pair}
    counts = incident_counts(pairs)
    extra = counts.loc[~counts.index.isin(routed)].head(max(0, 12 - len(routed))).index
    entities = counts.index[counts.index.isin(routed.union(extra))]
    matrix = pairs.pivot(index="source", columns="target", values="weight")
    matrix = matrix.reindex(index=entities, columns=entities).fillna(0)
    values = matrix.to_numpy()
    norm = Normalize(vmin=0, vmax=max(1, values.max()))
    figure = new_figure((11, 8), f"Source-to-target intensity  /  {period}",
                        f"{len(entities)} entities from the strongest pairs and highest overall activity.",
                        "GDELT training snapshots  ·  Diagonal cells exclude self-loops")
    axis = figure.add_axes([0.19, 0.18, 0.70, 0.61])
    axis.imshow(values, cmap=HEAT_COLORS, norm=norm, interpolation="none")
    axis.set_xticks(range(len(entities)), entities, rotation=38, ha="left")
    axis.set_yticks(range(len(entities)), entities)
    axis.xaxis.tick_top()
    axis.tick_params(colors=MUTED, length=0, labelsize=9, pad=6)
    axis.set_xticks(np.arange(len(entities) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(entities) + 1) - 0.5, minor=True)
    axis.tick_params(which="minor", length=0)
    axis.grid(which="minor", linewidth=0.6, color=BG)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for (row, column), value in np.ndenumerate(values):
        if row == column:
            axis.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1,
                                     color="#263748", lw=0, zorder=2))
            axis.text(column, row, "–", ha="center", va="center", color=MUTED, fontsize=9)
        elif value:
            axis.text(column, row, f"{value:,.0f}", ha="center", va="center", fontsize=8.5,
                      color=BG if norm(value) > 0.56 else INK,
                      weight="bold" if norm(value) > 0.56 else "normal")
    figure.text(0.84, 0.813, "TARGET", color=MUTED, weight="bold", fontsize=9, ha="right")
    figure.text(0.125, 0.49, "SOURCE", color=MUTED, weight="bold", fontsize=9, rotation=90)
    color_key(figure, [0.323, 0.126, 0.45, 0.016], HEAT_COLORS, norm, unit.capitalize())
    figure.savefig(output, dpi=180, facecolor=BG)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path,
                        default=ROOT / "inputs/gdelt_daily_bilateral_by_eventcode_add.duckdb")
    parser.add_argument("--mapping", type=Path, default=ROOT / "data/gdelt_mappings.pkl")
    period_args = parser.add_mutually_exclusive_group()
    period_args.add_argument("--month", type=lambda value: pd.Period(value, freq="M"))
    period_args.add_argument("--date", type=lambda value: pd.Period(value, freq="D"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eda/tkg")
    args = parser.parse_args()

    graph = GraphData(args.db, args.mapping)
    period = args.date or args.month or pd.Period("2022-02-24", freq="D")
    single_day = period.freqstr == "D"
    measure = "event_count" if single_day else "relation_edges"
    unit = "GDELT event records" if single_day else "relation-edge rows"
    daily, annual, roots, pairs = load_graph_statistics(graph, period)
    pairs = pairs.sort_values(measure, ascending=False, kind="stable")
    weighted_pairs = pairs[["source", "target", measure]].rename(columns={measure: "weight"})
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "daily_graph.csv", index=False)
    annual.to_csv(args.output / "annual_graph.csv")
    roots.to_csv(args.output / "relation_roots.csv")
    pairs.to_csv(args.output / f"directed_pairs_{period}.csv", index=False)
    plot_graph_activity(daily, args.output / "graph_activity.png")
    plot_world_map(weighted_pairs, period, args.output / f"world_map_{period}.png", unit)
    plot_directed_network(weighted_pairs, period, args.output / f"directed_network_{period}.png", unit)
    plot_pair_matrix(weighted_pairs, period, args.output / f"pair_matrix_{period}.png", unit)
    print(annual.round(4).to_string())
    print(f"\nLeading directed pairs in {period}")
    print(pairs.head().to_string(index=False))
    print(f"\nSaved figures and tables to {args.output}")


if __name__ == "__main__":
    main()
