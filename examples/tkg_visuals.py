"""Visualize monthly GDELT connections on a map, network and matrix."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import matplotlib.patheffects as effects
import numpy as np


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
    return (pairs.groupby("source").relation_edges.sum()
            .add(pairs.groupby("target").relation_edges.sum(), fill_value=0)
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


def plot_world_map(pairs, month, output):
    features = json.loads(WORLD.read_text(encoding="utf-8"))["features"]
    anchors = {f["properties"]["code"]: f["properties"]["anchor"] for f in features}
    counts = incident_counts(pairs)
    shown = counts.loc[counts.index.intersection(anchors)]
    norm = PowerNorm(gamma=0.55, vmin=0, vmax=max(1, shown.max()) if len(shown) else 1)
    mapped_pairs = pairs.loc[pairs.source.isin(anchors) & pairs.target.isin(anchors)]
    dyads, _ = ranked_dyads(mapped_pairs, 6)
    figure = new_figure((12, 7), f"Where GDELT links concentrate  /  {month}",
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
              "Incoming + outgoing relation-edge rows")
    if len(shown):
        figure.text(0.94, 0.116, "  ·  ".join(f"{k} {v:,.0f}" for k, v in shown.head(3).items()),
                    ha="right", color=INK, fontsize=10, weight="bold")
    figure.savefig(output, dpi=180, facecolor=BG)
    plt.close(figure)


def ranked_dyads(pairs, limit):
    endpoints = np.sort(pairs[["source", "target"]].to_numpy(dtype=str), axis=1)
    ranked = pairs.assign(left=endpoints[:, 0], right=endpoints[:, 1])
    totals = (ranked.groupby(["left", "right"]).relation_edges.sum()
              .nlargest(limit).index)
    edges = {(row.source, row.target): row.relation_edges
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


def plot_directed_network(pairs, month, output):
    if pairs.empty:
        return
    dyads, edges = ranked_dyads(pairs, 6)
    counts = incident_counts(pairs)
    positions = network_positions(dyads, counts)
    figure = new_figure((12, 6.5), f"Strongest directed connections  /  {month}",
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
    figure.text(0.945, 0.115, "Arrows point to the target; labels give edge counts.",
                color=MUTED, fontsize=10, ha="right")
    figure.savefig(output, dpi=180, facecolor=BG)
    plt.close(figure)


def plot_pair_matrix(pairs, month, output):
    if pairs.empty:
        return
    dyads, _ = ranked_dyads(pairs, 6)
    routed = {name for pair in dyads for name in pair}
    counts = incident_counts(pairs)
    extra = counts.loc[~counts.index.isin(routed)].head(max(0, 12 - len(routed))).index
    entities = counts.index[counts.index.isin(routed.union(extra))]
    matrix = pairs.pivot(index="source", columns="target", values="relation_edges")
    matrix = matrix.reindex(index=entities, columns=entities).fillna(0)
    values = matrix.to_numpy()
    norm = Normalize(vmin=0, vmax=max(1, values.max()))
    figure = new_figure((11, 8), f"Source-to-target intensity  /  {month}",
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
    color_key(figure, [0.323, 0.126, 0.45, 0.016], HEAT_COLORS, norm, "Relation-edge rows")
    figure.savefig(output, dpi=180, facecolor=BG)
    plt.close(figure)
