"""Draw the English retrieval head's archived input, learned update and decisions."""

from argparse import ArgumentParser
from pathlib import Path
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from prepare import CELLS, packed, sha, signed
from run import AGES, ARMS, HIDDEN, LAWS, RUN, SEEDS, WALSH, WIDTH, Head, eigenspace, panel, read_features, tensor_sha

PIN = "89ba04801db06525c8a443c2356d549e3c74682377e6f67af301067ae5607721"
ROLE, LANE = "hotpot-unseen-train", "joint_text"
CUTS = np.arange(0, 2.51, .05)
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if sum(CELLS[i] != CELLS[j]) == 1]
CODES = ["".join(map(str, row)) for row in CELLS]
COLORS = ("#007b90", "#cb521c")
SEED = SEEDS[0]


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def mean_components(x):
    """Compute H0 across radii, then average the eight-view curves over families."""
    x = center(x)
    scale = np.sqrt(np.square(x).sum(axis=2).mean(axis=1))
    distance = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=-1)
    distance = np.divide(distance, scale[:, None, None], out=np.zeros_like(distance),
                         where=scale[:, None, None] > 0)
    for via in range(x.shape[1]):
        distance = np.minimum(distance, np.maximum(distance[:, :, via:via+1], distance[:, via:via+1, :]))
    earlier = np.tril(np.ones((8, 8), dtype=bool), k=-1)
    first = ~np.any((distance[..., None] <= CUTS) & earlier[..., None], axis=2)
    return first.sum(axis=1).mean(axis=0)


def third_order(x):
    x = center(x)
    # Parseval on an eight-view balanced factorial, with all 48 coordinates kept.
    coefficient = np.einsum("v,fvd->fd", WALSH[:, -1], x) / 8
    return float(np.square(coefficient).sum() / (np.square(x).sum() / 8))


def plane(x, axes, unit):
    coords = center(x) @ axes
    return (coords.mean(axis=0) / unit).tolist()


@torch.no_grad()
def compute(fit_dir, held_dir, saved, agreement):
    lock = signed(saved / "fit.lock.json", PIN)
    chart_path = saved / "pca.npz"
    if lock["study"] != RUN or sha(chart_path) != lock["input_pca_sha256"]:
        raise ValueError("Fit archive identity changed")
    with np.load(chart_path, allow_pickle=False) as chart:
        basis = (chart["mu"], chart["axes"], float(chart["scale"]), float(chart["retained"]))
    fit, fit_pin, _ = read_features(fit_dir, "fit", lock["prepared_fit_sha256"])
    held, held_pin, bound = read_features(held_dir, "held")
    with gzip.open(agreement, "rt") as source:
        prior = json.load(source)
    if (bound, prior["fit_sha256"], prior["prepared_held_sha256"]) != (PIN, PIN, held_pin):
        raise ValueError("Held replay and feature receipts disagree")

    train, _, _ = panel(fit["train"], basis, LANE)
    q, key, sign = panel(held[ROLE], basis, LANE)
    arms = {}
    model = Head(torch.zeros(HIDDEN, WIDTH, dtype=torch.float64))

    def updates(query, arm):
        return ((model.terms(query) @ LAWS[ARMS.index(arm)]) @ model.outward).numpy()

    def load(arm, seed):
        name = f"{LANE}-{seed}-{arm}"
        record = lock["records"][name]
        path = saved / f"{name}.pt"
        if sha(path) != record["state_sha256"]:
            raise ValueError(f"Archived weight bytes changed for {name}")
        states = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(states) != AGES or any(tensor_sha(weights) != record["tensor_sha256"][str(age)]
                                        for age, weights in states.items()):
            raise ValueError(f"Archived tensor pin changed for {name}")
        return states

    def install(state):
        for target, source in zip(model.parameters(), state, strict=True):
            target.copy_(source)

    install(load("shifted_odd", SEED)[AGES[-1]])
    train_input = center(train.numpy())
    anchor = center(updates(train, "shifted_odd"))
    input_axes, input_retained = eigenspace(train_input.reshape(-1, WIDTH), 2)
    update_axes, update_retained = eigenspace(anchor.reshape(-1, WIDTH), 2)
    unit = float(np.sqrt(np.square(train_input).sum() / np.prod(train_input.shape[:2])))
    initial = q.numpy()
    input_plane = plane(initial, input_axes, unit)
    input_curve = mean_components(initial).tolist()
    input_third = third_order(initial)
    for arm in ARMS:
        frames = {}
        for seed in SEEDS:
            archive = prior["panels"][ROLE]["lanes"][LANE]["fits"][f"{seed}:{arm}"]
            for age, state in load(arm, seed).items():
                install(state)
                delta = updates(q, arm)
                mapped = initial + delta
                score = np.einsum("fvd,fd->fv", mapped, key.numpy())
                aligned = score * sign.numpy()
                good = aligned > 1e-9
                strict, point = good.all(axis=1).mean(), good.mean()
                reference = archive[str(age)]
                if (strict, point) != (reference["strict"], reference["point"]):
                    raise ValueError(f"Checkpoint cannot reproduce held decisions {arm} {seed} {age}")
                if seed == SEED:
                    frames[age] = {
                        "update": plane(delta, update_axes, unit),
                        "h0": mean_components(mapped).tolist(),
                        "third_order": third_order(mapped),
                        "margin": aligned.mean(axis=0).tolist(),
                        "points": [],
                        "families": [],
                    }
                frames[age]["points"].append(float(point))
                frames[age]["families"].append(float(strict))
        arms[arm] = [frames[age] for age in AGES]
    return {"study": "kam-english-checkpoint-geometry-v1", "fit": PIN, "fit_features": fit_pin,
            "held_features": held_pin, "seed": SEED, "seeds": SEEDS, "ages": AGES, "n": len(q),
            "input": input_plane, "input_retained": input_retained, "update_retained": update_retained,
            "input_third_order": input_third, "input_h0": input_curve, "radii": CUTS.tolist(),
            "edges": EDGES, "codes": CODES, "arms": arms}


def plot(data, output):
    arms = data["arms"]
    arm = "shifted_odd"
    frames = arms[arm]
    fig, grid = plt.subplots(2, 3, figsize=(13.3, 7.4), layout="constrained")
    fig.suptitle("What the English retrieval head learns", fontsize=20, fontweight="bold")
    radius = max(abs(x) for z in frames for pt in z["update"] for x in pt) * 1.25
    draw_centroids(np.asarray(data["input"]), grid[0, 0])
    input_radius = np.abs(data["input"]).max() * 1.15
    grid[0, 0].set(xlim=(-input_radius, input_radius), ylim=(-input_radius, input_radius),
                   title="A  Frozen input")
    grid[1, 0].axis("off")
    grid[1, 0].text(.03, .82, "Eight ways to ask for an article\n\nEach dot averages one cue state across\n512 held HotpotQA article pairs.\nLines change one cue at a time.\n\nTeal · even cue parity\nOrange · odd cue parity",
                    va="top", transform=grid[1, 0].transAxes, fontsize=11, linespacing=1.35)
    for ax, idx in zip(grid[:, 1], (1, -1), strict=True):
        draw_centroids(np.asarray(frames[idx]["update"]), ax)
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius),
               title=f"B  Learned change · update {data['ages'][idx]}")
    ax = grid[0, 2]
    ax.axhline(0, color="#888888", lw=1)
    margin = frames[-1]["margin"]
    ax.bar(data["codes"], margin, color=[COLORS[int(value < 0)] for value in margin])
    ax.set(title="C  Is the final score correct?", ylabel="Mean correct-candidate margin")
    ax.tick_params(axis="x", labelsize=9)
    ax = grid[1, 2]
    ax.plot(data["radii"], data["input_h0"], color="#444444", label="Frozen input", lw=3)
    ax.plot(data["radii"], frames[-1]["h0"], color="#cb521c", label="After training", ls="--", lw=2)
    ax.set(title="D  When do the views connect?", xlabel="Connection radius / within-family RMS", ylabel="Mean components")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(output.with_suffix("." + extension), dpi=170,
                    metadata={"CreationDate": None} if extension == "pdf" else None)
    plt.close(fig)


def draw_centroids(points, axis):
    axis.axhline(0, color="#dddddd", linewidth=.6)
    axis.axvline(0, color="#dddddd", linewidth=.6)
    for a, b in EDGES:
        axis.plot(*points[[a, b]].T, color="#a1aab4", lw=.8)
    axis.scatter(*points.T, c=[COLORS[sum(bits) % 2] for bits in CELLS], zorder=3, s=39)
    axis.set(aspect="equal", xlabel="First projection axis", ylabel="Second projection axis")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("fit_features", "held_features", "checkpoints", "held_receipt", "json", "figure"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = compute(args.fit_features, args.held_features, args.checkpoints, args.held_receipt)
    args.json.write_bytes(packed(result))
    plot(result, args.figure)
