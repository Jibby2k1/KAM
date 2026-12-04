"""Reexpress exact public projector summaries, with an optional authenticated CPU spectrum replay."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from itertools import combinations, product
from statistics import fmean


PARENT_SHA = "2ee71bc1a3d2ec9c17eb81f7c9beebc79121390f5a5d63b40f26832362061958"
WORKER_SHA = "7a20fa74ec0371dbc2dd0dd8e53e307d0951c9006364ace9b2777a31934479dd"
PROTOCOL_SHA = "3a202bcd7fbba0f70dc3db4db81e31e08ef81e80a86d068729f270614d6fb764"
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
BLOCKS = (8, 16, 24, 32)
PRECISIONS = ("stored_fp32", "rounded_bf16")
STATES = tuple(product(SEEDS, ARMS, AGES))
RANK = 64
TOL = 2e-11
FULL_PAIRS = 672


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_bytes(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Unexpected bytes for {path.name}")
    return data


def bounded(value):
    require(type(value) in (int, float) and math.isfinite(value) and -TOL <= value <= 1 + TOL,
            "quantity outside its closed unit interval")
    return min(1., max(0., float(value)))


def pair_summary(affinity, minimum_cosine, *, rank=RANK):
    """Return angular worst case and sharp upper bound from affinity alone."""
    require(type(rank) is int and rank > 0, "invalid rank")
    affinity, minimum_cosine = bounded(affinity), bounded(minimum_cosine)
    loss = (1 - minimum_cosine) * (1 + minimum_cosine)
    require(1-affinity <= loss+TOL and loss <= rank*(1-affinity)+TOL,
            "inconsistent mean and worst angle")
    return {
        "mean_affinity": affinity,
        "rms_directional_projection_loss": math.sqrt(1-affinity),
        "operator_gap": math.sqrt(loss),
        "max_principal_angle_degrees": math.degrees(math.atan2(math.sqrt(loss), minimum_cosine)),
        "affinity_only_operator_upper_bound": math.sqrt(min(1., rank*(1-affinity))),
    }


def identifiers(seed, arm, age):
    return {"seed": seed, "arm": arm, "age": age}


def group_pairs(site):
    for precision in PRECISIONS:
        bank = site["representations"][precision]
        within = (({"seed": seed, "arm": arm, "ages": [early, late]},
                   (seed, arm, early), (seed, arm, late))
                  for seed, arm, (early, late) in product(SEEDS, ARMS, combinations(AGES, 2)))
        maps = (({"seed": seed, "age": age}, (seed, ARMS[0], age), (seed, ARMS[1], age))
                for seed, age in product(SEEDS, AGES))
        fits = (({"seeds": [first, second], "arm": arm, "age": age},
                 (first, arm, age), (second, arm, age))
                for arm, age, (first, second) in product(ARMS, AGES, combinations(SEEDS, 2)))
        for name, expected in zip(("within_fit_age_pairs", "same_age_matched_arm_pairs",
                                  "same_age_same_arm_cross_fit_pairs"), (within, maps, fits), strict=True):
            for row, (tags, left, right) in zip(bank[name], expected, strict=True):
                yield row, tags, name, (precision, left), (precision, right)
    for row, state in zip(site["same_checkpoint_precision_pairs"], STATES, strict=True):
        yield row, identifiers(*state), "same_checkpoint_precision_pairs", (PRECISIONS[0], state), (PRECISIONS[1], state)


def checked_receipt(path, expected=PARENT_SHA):
    base = json.loads(exact_bytes(path, expected))
    require(base["study"] == "kam-live-token-adapter-up-subspace-trajectory-v1"
            and base["implementation_sha256"] == WORKER_SHA and base["protocol_sha256"] == PROTOCOL_SHA
            and base["axes"] == {"seeds": list(SEEDS), "arms": list(ARMS), "ages": list(AGES),
                                 "blocks": list(BLOCKS), "zero_based_layers": [b-1 for b in BLOCKS]}
            and base["checkpoint_count"] == len(STATES)
            and base["random_plane_reference"]["rank"] == RANK
            and all(base[key] is False for key in ("model_loaded", "inference_run", "outcomes_opened",
                                                   "optimization_run"))
            and tuple(site["block"] for site in base["sites"]) == BLOCKS,
            "parent receipt violates the published cohort or CPU scope")
    return base


def matched_age_contrasts(rows):
    """Describe the paired SiLU-minus-linear worst gap for each within-fit age interval."""
    report = []
    for precision, block, age in product(PRECISIONS, BLOCKS, combinations(AGES, 2)):
        matched = {(row["seed"], row["arm"]): row["operator_gap"] for row in rows
                   if row["block"] == block and row["left_precision"] == precision
                   and row["comparison"] == "within_fit_age_pairs" and tuple(row["ages"]) == age}
        require(set(matched) == set(product(SEEDS, ARMS)), "missing paired age results")
        values = [matched[seed, ARMS[1]]-matched[seed, ARMS[0]] for seed in SEEDS]
        report.append({"block": block, "precision": precision, "ages": list(age),
                       "difference_by_fixed_seed": dict(zip(map(str, SEEDS), values, strict=True)),
                       "mean_silu_minus_linear_operator_gap": fmean(values)})
    return report


def receipt_projection(base, replay=None):
    rows = []
    for site in base["sites"]:
        block = site["block"]
        for old, tags, group, left, right in group_pairs(site):
            require(all(old[key] == value for key, value in tags.items()), "pair order or identity drift")
            rows.append({"block": block, "comparison": group, "left_precision": left[0],
                         "right_precision": right[0], **tags,
                         **pair_summary(old["affinity"], old["cosines"]["min"])})
            if replay is not None:
                rows[-1]["new_spectrum"] = replay(block, left, right, old, rows[-1])
    require(len(rows) == FULL_PAIRS, "pair count drift")
    return {"comparison_count": len(rows), "pairs": rows, "paired_age_contrasts": matched_age_contrasts(rows)}


def eig_max_psd(gram):
    import torch

    symmetric = (gram + gram.T) * .5
    spectrum = torch.linalg.eigvalsh(symmetric)
    low, high = float(spectrum[0]), float(spectrum[-1])
    require(math.isfinite(low) and math.isfinite(high) and low >= -TOL*max(high, 1.),
            "inconsistent residual Gram spectrum")
    return max(high, 0.)


def directional_atlas(left_frame, right_frame, left_weight, left_spectral_norm):
    """Cross-check the gap and measure outgoing operator energy outside the recipient span."""
    cross = right_frame.T @ left_frame
    residual = left_frame - right_frame @ cross
    gram = residual.T @ residual
    left_factor = left_frame.T @ left_weight
    require(math.isfinite(left_spectral_norm) and left_spectral_norm > 0., "invalid up spectral norm")
    scaled = left_factor / left_spectral_norm
    return math.sqrt(eig_max_psd(gram)), math.sqrt(eig_max_psd(scaled.T @ gram @ scaled))


def spectrum_report(left, right, left_weight, right_weight, parent, derived):
    import torch

    # The existing rank check supplies both actual retained 64D bases.
    require(left.frame.shape == right.frame.shape, "unequal ranks")
    cosines = torch.linalg.svdvals(left.frame.T @ right.frame)
    require(cosines.numel() == left.frame.shape[1] and bool(torch.isfinite(cosines).all())
            and float(cosines[0]) <= 1+TOL and float(cosines[-1]) >= -TOL,
            "invalid principal cosines")
    cosines = cosines.clamp(0., 1.)
    losses_sq = (1-cosines) * (1+cosines)
    old_min = parent["cosines"]["min"]
    require(abs(float(cosines[-1])-old_min) <= TOL
            and abs(float(cosines.square().mean())-parent["affinity"]) <= TOL,
            "archived affinity or minimum cosine failed replay")
    fwd, fwd_weighted = directional_atlas(left.frame, right.frame, left_weight, left.audit["sigma_max"])
    rev, rev_weighted = directional_atlas(right.frame, left.frame, right_weight, right.audit["sigma_max"])
    target_squared = derived["operator_gap"]**2
    require(abs(fwd*fwd-target_squared) <= TOL and abs(rev*rev-target_squared) <= TOL
            and fwd_weighted <= fwd+TOL and rev_weighted <= rev+TOL,
            "principal angles or operator norm reconciliation failed")
    total = float(losses_sq.sum())
    losses = losses_sq.sqrt()
    return {
        "directions_with_loss_at_least": {str(cut): int(torch.count_nonzero(losses >= cut))
                                           for cut in (.10, .25, .50, .75, .90)},
        "tail_loss_share": (None if total <= cosines.numel()*TOL else
                             {str(k): float(losses_sq[-k:].sum())/total for k in (1, 4, 8)}),
        "left_to_right_relative_up_operator_leakage": bounded(fwd_weighted),
        "right_to_left_relative_up_operator_leakage": bounded(rev_weighted),
        "max_squared_reconciliation_error": max(abs(fwd*fwd-target_squared), abs(rev*rev-target_squared)),
    }


def load_worker():
    spec = importlib.util.find_spec("up_subspace_trajectory")
    require(spec is not None and spec.origin is not None, "missing original CPU worker on PYTHONPATH")
    exact_bytes(Path(spec.origin), WORKER_SHA)
    import up_subspace_trajectory

    return up_subspace_trajectory


def replay_projection(base, work, fit_authority, protocol):
    import torch

    m = load_worker()
    exact_bytes(protocol, PROTOCOL_SHA)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        weights, provenance = m.load_grid(work, fit_authority)
        require(provenance == base["checkpoint_provenance"], "checkpoint provenance drift")
        active_block, frames, operands = None, None, None

        def replay(block, left, right, old, derived):
            nonlocal active_block, frames, operands
            if active_block != block:
                raw = weights.pop(block)
                frames = m.site_bases(raw)
                operands = {
                    precision: {state: (w.double() if precision == PRECISIONS[0] else w.bfloat16().double())
                                for state, w in raw.items()}
                    for precision in PRECISIONS
                }
                active_block = block
            lp, ls = left
            rp, rs = right
            return spectrum_report(frames[lp][ls], frames[rp][rs], operands[lp][ls], operands[rp][rs],
                                   old, derived)

        return receipt_projection(base, replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("receipt", "work", "fit-authority", "protocol", "out"):
        parser.add_argument(f"--{key}", type=Path, required=key in ("receipt", "out"))
    args = parser.parse_args()
    replay_args = (args.work, args.fit_authority, args.protocol)
    require(all(replay_args) or not any(replay_args), "supply work, fit authority and parent protocol together")
    require(not os.path.lexists(args.out), "deterministic result must use a new output")
    base = checked_receipt(args.receipt)
    report = replay_projection(base, *replay_args) if all(replay_args) else receipt_projection(base)
    report.update({"study": "kam-live-token-up-subspace-tail-audit-v1",
                   "parent_receipt_sha256": PARENT_SHA, "parent_implementation_sha256": WORKER_SHA,
                   "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "scope": "descriptive_fixed_checkpoint_geometry",
                   "checkpoint_replay": bool(all(replay_args)),
                   "model_run": False, "outcomes_opened": False})
    payload = (json.dumps(report, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode()
    with os.fdopen(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(payload)
    print(hashlib.sha256(payload).hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
