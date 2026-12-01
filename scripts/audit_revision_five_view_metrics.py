"""Generated fixture for exact five-view scoring and paired crossed weighting."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


VIEW_ORDER = ("previous", "revised", "sham", "unchanged_write", "withheld")


def score(logits, labels):
    """Return casewise joint correctness, view flags, and closed-candidate NLL.

    Scores have dimensions seed, method, case, view, and candidate. Each
    case's candidate positions refer to the same values across its five views.
    A candidate may have zero probability. Keep any resulting infinite loss.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if logits.ndim != 5 or logits.shape[3] != len(VIEW_ORDER) or min(logits.shape) < 1:
        raise ValueError("expected nonempty [seed, method, case, 5, candidate] scores")
    if (labels.shape != logits.shape[2:4] or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= logits.shape[-1])):
        raise ValueError("invalid gold candidate indices")
    if np.isnan(logits).any() or np.isposinf(logits).any():
        raise ValueError("candidate scores must be finite or negative infinity")
    peaks = logits.max(axis=-1, keepdims=True)
    if not np.isfinite(peaks).all():
        raise ValueError("every view must have at least one possible candidate")
    shifted = logits - peaks
    gold = np.take_along_axis(shifted, labels[None, None, :, :, None], axis=-1)[..., 0]
    nll = np.log(np.exp(shifted).sum(axis=-1)) - gold
    exact = logits.argmax(axis=-1) == labels[None, None, :, :]
    return {"joint": exact.all(axis=-1), "view_exact": exact, "view_nll": nll}


def check_group_disjoint_witness(target_group, sham_group):
    """Check that every target and sham group is unique across a witness panel."""
    target_group, sham_group = np.asarray(target_group), np.asarray(sham_group)
    if target_group.ndim != 1 or target_group.shape != sham_group.shape or not target_group.size:
        raise ValueError("each witness case needs one target group and one sham group")
    groups = np.concatenate((target_group, sham_group))
    if np.unique(groups).size != groups.size:
        raise ValueError("the witness reuses an upstream family across cases or roles")
    return target_group.size


def crossed_intervals(deltas, source_component, publication, *, draws, rng_seed):
    """Use paired positive multiplier draws per seed, source, and publication.

    Deltas must preserve the same seed/case rows for each compared arm. For
    the group-disjoint witness, one source factor level corresponds to each
    case. In other panels it must be the component after grouping dependent
    target and sham roles. Draws are shared across all contrasts.
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.ndim != 3 or min(deltas.shape) < 1 or not np.isfinite(deltas).all():
        raise ValueError("expected finite seed-by-contrast-by-case deltas")
    seed_count, contrast_count, case_count = deltas.shape
    if draws < 1:
        raise ValueError("need at least one multiplier draw")

    def factor(values):
        values = np.asarray(values)
        if values.shape != (case_count,):
            raise ValueError("one factor label required per case")
        uniq, positions = np.unique(values, return_inverse=True)
        return len(uniq), positions

    sources, source_ix = factor(source_component)
    blocks, block_ix = factor(publication)
    rng = np.random.default_rng(rng_seed)
    estimates = np.empty((draws, contrast_count))
    flattened = deltas.reshape(seed_count, -1)
    for start in range(0, draws, 128):
        stop = min(start + 128, draws)
        n = stop - start
        sw = rng.exponential(size=(n, seed_count))
        fw = rng.exponential(size=(n, sources))[:, source_ix]
        bw = rng.exponential(size=(n, blocks))[:, block_ix]
        cw = fw * bw
        denom = sw.sum(axis=1) * cw.sum(axis=1)
        if np.any(denom <= 0):
            raise ValueError("invalid zero-weight multiplier draw")
        se = (sw @ flattened).reshape(n, contrast_count, case_count)
        estimates[start:stop] = np.einsum("bcn,bn->bc", se, cw) / denom[:, None]
    return {"point": deltas.mean(axis=(0, 2)),
            "percentile_95": np.quantile(estimates, [0.025, 0.975], axis=0).T,
            "groups": {"seeds": seed_count, "sources": sources, "publications": blocks}}


def generated_fixture():
    case_count, seed_count = 24, 4
    labels = np.tile(np.array([0, 1, 0, 0, 2]), (case_count, 1))
    declared_limit = np.log(3125 / 27) / 5
    probabilities = np.array([.6, .2, .2])
    logits = np.broadcast_to(np.log(probabilities), (seed_count, 2, case_count, 5, 3)).copy()
    logits[:, 1, :, :, :] = -np.inf
    logits[:, 1, np.arange(case_count)[:, None], np.arange(5), labels] = 0.
    output = score(logits, labels)
    assert not output["joint"][:, 0].any() and output["joint"][:, 1].all()
    assert output["view_exact"][:, 0].mean() == .6
    assert np.isclose(output["view_nll"][:, 0].mean(), declared_limit, atol=1e-15)
    assert np.all(output["view_nll"][:, 1] == 0)
    impossible = logits.copy()
    impossible[:, 1, 0, 0, :] = [-np.inf, 0, -np.inf]
    impossible_loss = score(impossible, labels)["view_nll"][:, 1]
    assert np.isposinf(impossible_loss[:, 0, 0]).all()
    assert np.all(impossible_loss[:, 1:] == 0.)
    assert np.isclose(probabilities[0] ** 3 * probabilities[1] * probabilities[2], 27 / 3125)
    asserted = check_group_disjoint_witness(np.arange(case_count), np.arange(case_count, 2 * case_count))
    assert asserted == case_count
    for target, sham in (([0, 0], [2, 3]), ([0, 1], [0, 3]), ([0, 1], [2, 2])):
        try:
            check_group_disjoint_witness(target, sham)
        except ValueError:
            continue
        raise AssertionError("duplicate witness group passed")
    rng = np.random.default_rng(41753)
    varied = rng.integers(-1, 2, size=(seed_count, case_count))
    effect = output["joint"][:, 1].astype(float) - output["joint"][:, 0]
    contrasts = np.stack((effect, -effect, effect * 0, varied, -varied), axis=1)
    intervals = crossed_intervals(contrasts, np.arange(case_count), np.repeat(np.arange(6), 4),
                                  draws=1000, rng_seed=41759)
    assert np.allclose(intervals["percentile_95"][:3], [[1, 1], [-1, -1], [0, 0]], atol=1e-15)
    assert np.allclose(intervals["percentile_95"][3], -intervals["percentile_95"][4, ::-1], atol=1e-15)
    encoded = {key: value.tolist() if isinstance(value, np.ndarray) else value
               for key, value in intervals.items()}
    return {"protocol": "kam-ld12-generated-five-view-metrics-smoke-v1",
            "scope": "Generated fixtures only. No natural labels or fitted model outcomes.",
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "view_order": VIEW_ORDER, "same_input_argmax_view_accuracy": .6,
            "same_input_argmax_joint_accuracy": 0., "stateless_five_view_mean_nll": declared_limit,
            "independent_draw_joint_limit": 27 / 3125, "target_sham_duplicate_gate_checked": True, "impossible_gold_kept_as_infinite_nll": True,
            "group_disjoint_case_count": asserted, "generated_crossed_intervals": encoded}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(generated_fixture(), indent=2, sort_keys=True, allow_nan=False) + "\n")
