"""Draw a finite predictive trust region for a two-coordinate logistic example."""
import argparse

import matplotlib.pyplot as plt
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main(output):
    design = np.array([[1, .5], [1, 1.1], [1, 1.4], [1, 2.4], [1, 3.0], [1, 3.4]])
    logits = np.array([-1, -.6, .5, 1.1, 1.65, .2])
    labels = np.array([1, 0, 1, 0, 0, 1])
    budget = .035
    p = sigmoid(logits)
    gradient = design.T @ (p - labels) / len(p)
    fisher = design.T @ ((p * (1 - p))[:, None] * design) / len(p)

    def kl(delta):
        shift = delta @ design.T
        return (np.logaddexp(0, logits + shift) - np.logaddexp(0, logits) - p * shift).mean(-1)

    def soft_fit(weight):
        soft = p + weight * (labels - p)
        delta = np.zeros(2)
        for _ in range(20):
            probability = sigmoid(logits + design @ delta)
            derivative = design.T @ (probability - soft) / len(p)
            if np.linalg.norm(derivative) < 1e-13:
                return delta
            curvature = design.T @ ((probability * (1 - probability))[:, None] * design) / len(p)
            delta -= np.linalg.solve(curvature, derivative)
        raise RuntimeError("Soft-label fit did not converge")

    fisher_direction = np.linalg.solve(fisher, -gradient)

    def at_budget(path):
        lower, upper = 0., 1.
        assert kl(path(upper)) > budget
        for _ in range(45):
            middle = (lower + upper) / 2
            if kl(path(middle)) > budget:
                upper = middle
            else:
                lower = middle
        step = path((lower + upper) / 2)
        assert abs(float(kl(step)) - budget) < 1e-12
        return step

    exact = at_budget(soft_fit)
    approximate = at_budget(lambda amount: amount * fisher_direction)
    x1, x2 = np.meshgrid(np.linspace(-1.9, 1.9, 401), np.linspace(-.9, .9, 401))
    grid = np.stack([x1, x2], axis=-1)
    movement = kl(grid)
    quadratic = np.einsum("...i,ij,...j->...", grid, fisher, grid) / 2
    linear = grid @ gradient
    teal, blue, amber = "#14675a", "#254d87", "#9d591b"
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    fig.patch.set_facecolor("#f7f9fb")
    ax.set_facecolor("#f7f9fb")
    ax.contourf(x1, x2, movement, levels=[0, budget], colors=["#d8eee7"])
    ax.contour(x1, x2, movement, levels=[budget], colors=[teal], linewidths=[2.3])
    ax.contour(x1, x2, quadratic, levels=[budget], colors=[blue], linestyles=["--"], linewidths=[1.6])
    ax.contour(x1, x2, linear, levels=[gradient @ exact], colors=[amber], linestyles=[":"], linewidths=[1.8])
    ax.scatter(*exact, color=teal, marker="D", s=53, zorder=5)
    ax.scatter(*approximate, facecolors="white", edgecolors=blue, linewidths=1.6, s=47, zorder=6)
    ax.scatter(0, 0, color="#273949", s=16)
    zoom = ax.inset_axes([.07, .10, .28, .28], facecolor="#f7f9fb")
    center = (exact + approximate) / 2
    width = np.maximum(np.abs(exact - approximate) * 2.8, [.028, .019])
    zx, zy = np.meshgrid(*(np.linspace(center[i] - width[i], center[i] + width[i], 151)
                           for i in range(2)))
    local = np.stack([zx, zy], axis=-1)
    zoom.contour(zx, zy, kl(local), levels=[budget], colors=[teal], linewidths=[1.4])
    zoom.contour(zx, zy, local @ gradient, levels=[gradient @ exact],
                 colors=[amber], linestyles=[":"], linewidths=[1.3])
    zoom.scatter(*exact, color=teal, marker="D", s=29, zorder=5)
    zoom.scatter(*approximate, facecolors="white", edgecolors=blue, linewidths=1.4, s=28, zorder=6)
    zoom.set(xticks=[], yticks=[], title="Boundary detail")
    zoom.title.set_fontsize(8)
    labels = [
        (teal, "-", "Exact KL boundary"),
        (blue, "--", "Fisher ellipse"),
        (amber, ":", "Tangent equal-gain line"),
    ]
    for color, style, label in labels:
        ax.plot([], [], color=color, linestyle=style, label=label)
    ax.scatter([], [], color=teal, marker="D", label="Exact step")
    ax.scatter([], [], facecolors="white", edgecolors=blue, label="Rescaled Fisher step")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title("Two updates at the same prediction movement", loc="left", fontsize=15, weight="bold")
    ax.set_xlabel("Change in intercept")
    ax.set_ylabel("Change in feature weight")
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.13, right=.96, bottom=.13, top=.9)
    fig.savefig(output, dpi=170)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    main(parser.parse_args().output)
