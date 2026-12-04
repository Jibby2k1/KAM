"""Plot a metric-checked 2D view of the paired write-basis trajectories."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


SEEDS = ("731201", "731211", "731221")
LABELS = tuple(f"top4-{route}-{age}" for route in ("odd", "silu") for age in (4, 8, 16, 32))
INK, SUBTLE = "#1e2a3a", "#536479"
PALE = "#cbd6e2"
ROUTES = (("Odd comparator", "#00806b", "o"), ("SiLU", "#8853a2", "s"))


def project(distance):
    """Classical MDS with transparent metric distortion and no claimed basis axes."""
    square = distance**2
    centered = np.eye(len(distance)) - np.ones_like(distance) / len(distance)
    gram = -0.5 * centered @ square @ centered
    eigenvalues, vectors = np.linalg.eigh(gram)
    if eigenvalues[0] < -1e-10 * max(1., eigenvalues[-1]):
        raise ValueError("safe metric is not a Euclidean distance matrix")
    positive = eigenvalues.clip(0.)
    axes = vectors[:, -2:][:, ::-1].copy()
    for axis in axes.T:
        pivot = int(np.argmax(np.abs(axis)))
        if axis[pivot] < 0:
            axis *= -1
    coordinates = axes * np.sqrt(positive[-2:][::-1])
    centered_energy = float(positive[-2:].sum() / positive.sum()) if positive.sum() > 0 else None
    embedded = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
    norm = np.linalg.norm(distance)
    stress = float(np.linalg.norm(distance - embedded) / norm) if norm > 0 else None
    return coordinates, centered_energy, stress


def prepare(report):
    if report["study"] != "kam-nq-native-training-map-geometry-v2" or set(report["seeds"]) != set(SEEDS):
        raise ValueError("expected the complete frozen checkpoint geometry scope")
    rows = []
    for seed in SEEDS:
        graph = report["seeds"][seed]["between_routes"]["paired"]["normalized_closed_distance_graph"]
        if graph is None:
            rows.append(None)
            continue
        raw = np.array(graph["normalized_frobenius_distance"], dtype=float)
        if (tuple(graph["vertex_order"]) != LABELS or raw.shape != (8, 8) or not np.isfinite(raw).all()
                or not np.array_equal(raw, raw.T) or np.any(raw < 0) or np.any(raw > 2. + 1e-12)
                or np.any(np.diag(raw) != 0)):
            raise ValueError("invalid exact eight-checkpoint distance grid")
        within = max(graph["within_odd"], graph["within_silu"])
        across = graph["first_cross"]
        gap = max(0., across - within)
        if gap != graph["separation_window_width"] or float(raw[:4, 4:].min()) != across:
            raise ValueError("the graph release does not match its distances")
        coords, fraction, stress = project(raw)
        radius = (within + across) / 2 if within < across else within
        rows.append((raw, coords, fraction, stress, radius, gap))
    return rows


def draw_panel(axis, data, label, limit):
    axis.set_title(label, loc="left", color=INK, fontsize=13, fontweight="bold", pad=9)
    if data is None:
        axis.text(.5, .5, "Direction undefined at a saved age", transform=axis.transAxes,
                  ha="center", color=SUBTLE, fontsize=9.5)
        axis.set_axis_off()
        return
    raw, coords, energy, stress, radius, gap = data
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_edgecolor("#dae3eb")

    for left in range(8):
        for right in range(left + 1, 8):
            if raw[left, right] <= radius:
                points = coords[[left, right]]
                axis.plot(points[:, 0], points[:, 1], color=PALE, linewidth=1.05, zorder=0)
    for index, (name, color, marker) in enumerate(ROUTES):
        group = coords[index * 4:(index + 1) * 4]
        style = "solid" if index == 0 else (0, (3, 2))
        axis.plot(group[:, 0], group[:, 1], color=color, linewidth=1.2, alpha=.9, marker=marker,
                  markersize=4.8, label=name, linestyle=style, zorder=2)
    for age, point, offset in zip((4, 8, 16, 32), (coords[:4] + coords[4:]) / 2,
                                  ((5, -13), (4, 10), (-1, 13), (1, -14)), strict=True):
        axis.annotate(str(age), point, xytext=offset, textcoords="offset points", color=INK, fontsize=8.5,
                      ha="center", va="center")
    energy_label = f"{energy:.1%} centered energy" if energy is not None else "Zero metric spread"
    stress_label = f"{stress:.1%} distance stress" if stress is not None else "stress undefined"
    axis.set_xlabel(f"{energy_label} · {stress_label}\nGraph radius {radius:.3f} · separation width {gap:.3f}",
                    fontsize=8.7, labelpad=8, color=SUBTLE)


def plot(report, output):
    rows = prepare(report)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 3, figsize=(12.9, 5.05), facecolor="white")
    figure.subplots_adjust(left=.062, right=.966, bottom=.21, top=.71, wspace=.23)
    max_coordinate = max((float(np.abs(data[1]).max()) for data in rows if data is not None), default=1.)
    limit = max(max_coordinate * 1.28, 1e-2)
    figure.text(.045, .941, "The two query routes learn similar write directions",
                color=INK, fontsize=21, fontweight="bold")
    figure.text(.045, .876, "Natural Questions · paired write basis · direction only · three fixed matched seeds",
                color=SUBTLE, fontsize=11)
    for axis, row, seed in zip(axes, rows, SEEDS, strict=True):
        draw_panel(axis, row, f"Seed {seed}", limit)
    first = next((axis for axis, row in zip(axes, rows, strict=True) if row is not None), None)
    if first is not None:
        traces, labels = first.get_legend_handles_labels()
        figure.legend(traces, labels, loc="upper left", bbox_to_anchor=(.062, .825), frameon=False,
                      fontsize=9, labelcolor=INK, ncol=2, borderaxespad=0)
    figure.text(.045, .079, "Numbers mark training exposures. Pale edges use exact high-dimensional distances. "
                "The panels have independent projection axes.", color=SUBTLE, fontsize=8.8)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                         "Title": "Natural Questions write-map checkpoint geometry"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("geometry", type=Path)
    cli.add_argument("geometry_sha256")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.geometry.read_bytes()
    if sha256(raw).hexdigest() != args.geometry_sha256:
        raise ValueError("the figure requires the authenticated geometry grade")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
