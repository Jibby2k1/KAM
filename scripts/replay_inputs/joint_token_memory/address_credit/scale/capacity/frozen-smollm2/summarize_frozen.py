"""Prespecified frozen-head decisions from sealed whole-group receipts."""
import argparse
import math
from pathlib import Path

import numpy as np

from fit_address import ARMS, SEEDS, read, sha, write

ROLES = {"web": (512, 65536), "policy": (8, 8192)}
CONTRASTS = (
    ("dot-correct", "dot-nll"), ("dot-correct", "dot-rotated"),
    ("product-correct", "product-nll"), ("product-correct", "product-rotated"),
    ("product-correct", "dot-correct"),
)
DRAWS = 10000
MIN_GAIN = .005
METRICS = ("nll", "eligible", "recovered", "hit_mass", "edits", "moved", "edit_nll")


def intervals(group_draws, seed_draws, difference, counts):
    values = group_draws @ difference
    denominator = len(SEEDS) * (group_draws @ counts)
    observed = denominator > 0
    assert observed.any()
    means = (values[observed] * seed_draws[observed]).sum(1) / denominator[observed]
    return np.quantile(means, [.025, .975]).tolist()


def summarize(receipt):
    roles = receipt["rows"]
    groups = sorted(roles["full"])
    assert len(groups) == receipt["groups"] and all(set(rows) == set(groups) for rows in roles.values())
    counts = np.array([roles["full"][g]["targets"] for g in groups])
    assert counts.sum() == receipt["targets"]
    assert all(np.array_equal(counts, [v[g]["targets"] for g in groups]) for v in roles.values())
    rng = np.random.default_rng(620763)
    group_weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), DRAWS)
    seed_weights = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), DRAWS)

    def panel(name, metric):
        return np.array([[roles[f"{name}-{seed}"][g][metric] for seed in SEEDS] for g in groups])

    arms, comparisons = {}, {}
    for arm in ARMS:
        values = {metric: panel(arm, metric) for metric in METRICS}
        nll = values["nll"].sum(0) / counts.sum()
        available, hit = (values[k].sum(0) for k in ("eligible", "recovered"))
        assert np.all(available > 0) and np.all((0 <= hit) & (hit <= available))
        arms[arm] = dict(nll=float(nll.mean()), perplexity=math.exp(nll.mean()), seed_nll=nll.tolist(),
                         eligible=available.tolist(), recovered=hit.tolist(),
                         recovery=float((hit / available).mean()),
                         vote_mass=float(values["hit_mass"].sum() / counts.sum() / len(SEEDS)),
                         edited_targets=values["edits"].sum(0).tolist(),
                         moved_mass=float(values["moved"].sum() / counts.sum() / len(SEEDS)),
                         edit_nll=float(values["edit_nll"].sum() / counts.sum() / len(SEEDS)))
    for treatment, control in CONTRASTS:
        difference = panel(control, "nll") - panel(treatment, "nll")
        eligible_t = panel(treatment, "eligible")
        eligible_c = panel(control, "eligible")
        assert np.array_equal(eligible_t, eligible_c) and np.all(eligible_t == eligible_t[:, :1])
        recovery = panel(treatment, "recovered") - panel(control, "recovered")
        nll = float(difference.sum() / counts.sum() / len(SEEDS))
        ci = intervals(group_weights, seed_weights, difference, counts)
        available = eligible_t[:, 0]
        comparisons[f"{treatment} vs {control}"] = dict(
            gain=nll, interval=ci, pass_criterion=nll >= MIN_GAIN and ci[0] > 0,
            seed_gains=(difference.sum(0) / counts.sum()).tolist(),
            recovery=float(recovery.sum() / available.sum() / len(SEEDS)),
            recovery_interval=intervals(group_weights, seed_weights, recovery, available))

    baselines = {}
    for name in ("cropped", "full", "lexical", "wide"):
        if name in ("cropped", "full"):
            loss = sum(roles[name][g]["nll"] for g in groups) / counts.sum()
            per_seed = None
        else:
            per_seed = (panel(name, "nll").sum(0) / counts.sum()).tolist()
            loss = sum(per_seed) / len(per_seed)
        baselines[name] = dict(nll=loss, perplexity=math.exp(loss), seed_nll=per_seed)
    return dict(groups=len(groups), targets=int(counts.sum()), arms=arms, contrasts=comparisons,
                frozen_baselines=baselines)


def run(root):
    sealpath = root / "FIT_SEAL.json"
    seal = read(sealpath)
    scores, sources, lineage = {}, {}, {}
    for name, (groups, targets) in ROLES.items():
        p = root / "held_scores" / f"{name}.json"
        d = read(p)
        assert d["role"] == name and (d["groups"], d["targets"]) == (groups, targets)
        assert d["seal"] == sha(sealpath) and d["evaluation"] == sha(root / "score_held.py")
        assert d["tape"] == sha(root / "held_tape" / f"{name}.npz")
        assert d["bank"] == sha(root / "held_bank" / f"{name}.npy")
        scores[name] = summarize(d)
        sources[name] = sha(p)
        lineage[name] = (d["wide_seal"], d["checkpoint"])
    assert len(set(lineage.values())) == 1
    for arm in ARMS:
        selected = {str(seed): seal["selections"][f"{arm}-{seed}"]["step"] for seed in SEEDS}
        for panel in scores.values():
            panel["arms"][arm]["steps"] = selected
            panel["arms"][arm]["selected_exposure"] = {seed: step * 16 * 128 for seed, step in selected.items()}
    contrasts = {
        f"{t} vs {c}": all(p["contrasts"][f"{t} vs {c}"]["pass_criterion"] for p in scores.values())
        for t, c in CONTRASTS}
    claim = {
        geometry: all(contrasts[f"{geometry}-correct vs {geometry}-{control}"] for control in ("nll", "rotated"))
        for geometry in ("dot", "product")}
    claim["product_increment"] = contrasts["product-correct vs dot-correct"]
    output = root / "FROZEN_RESULTS.json"
    assert not output.exists()
    write(output, dict(arms=list(ARMS), seeds=list(SEEDS), primary_min_gain=MIN_GAIN, draws=DRAWS,
                       seal=sha(sealpath), input_receipts=sources, roles=scores, replicated=claim,
                       analysis=sha(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
