"""Authenticate fixed training-probe results and apply the registered age-matching rule."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from fit_probe_layout import (
    AGES, ARCHIVE_SHA256, ARMS, AUTHORITY_SHA256, BATCHES, DOMAINS, MODEL, PROTOCOL_SHA256,
    REVISION, ROLE_BATCHES, ROLES, SEEDS, TOKEN_MANIFEST_SHA256, TRAINING_SHA256, canonical,
)


WORKER = "kam-live-token-fit-loss-worker-v1"
LAYOUT = "kam-live-token-fixed-fit-probe-layout-v1"
STUDY = "kam-live-token-fixed-fit-probe-result-v1"
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
METRICS = ("ce", "kl")
DRAW_COUNT = 8192
DRAW_SEED = 731256
TOLERANCE = .010
HEX = re.compile(r"[a-f0-9]{64}\Z")
JOB_ID = re.compile(r"[1-9][0-9]*\Z")
COMMON_PINS = {"protocol_sha256": PROTOCOL_SHA256, "authority_sha256": AUTHORITY_SHA256,
               "archive_sha256": ARCHIVE_SHA256, "training_sha256": TRAINING_SHA256,
               "token_manifest_sha256": TOKEN_MANIFEST_SHA256}


def demand(test, message):
    if not test:
        raise ValueError(message)


def pinned_json(filename, stamp):
    path = Path(filename)
    demand(HEX.fullmatch(stamp) and path.is_file() and not path.is_symlink(), "missing ordinary receipt or digest")
    data = path.read_bytes()
    demand(sha256(data).hexdigest() == stamp, "receipt bytes differ from their independent digest")
    return json.loads(data)


def admit_layout(layout, authority):
    fields = {"study", "retained_batches_per_role", "model_scores_computed", "fit_pins"}
    demand(set(layout) == fields and layout["study"] == LAYOUT and layout["model_scores_computed"] is False
           and layout["retained_batches_per_role"] == ROLE_BATCHES
           and set(layout["fit_pins"]) == set(map(str, SEEDS)), "the CPU probe layout is incomplete")
    for seed, pins in layout["fit_pins"].items():
        exposures = {authority["fits"][seed][arm]["exposure_sha256"] for arm in ARMS}
        demand(set(pins) == set(COMMON_PINS) | {"exposure_sha256", "role_tokens_sha256"}
               and all(pins[name] == pin for name, pin in COMMON_PINS.items())
               and exposures == {pins["exposure_sha256"]}
               and set(pins["role_tokens_sha256"]) == set(ROLES)
               and len(set(pins["role_tokens_sha256"].values())) == len(ROLES)
               and all(HEX.fullmatch(value) for value in pins["role_tokens_sha256"].values()),
               "CPU layout does not match the frozen common inputs and two distinct roles")


def score_array(batch, *, base=False):
    demand(set(batch) == set(DOMAINS), "a batch lost its original domain composition")
    for domain in DOMAINS:
        values = batch[domain]
        demand(set(values) == set(METRICS)
               and all(type(v) in (int, float) and math.isfinite(v) for v in values.values())
               and values["ce"] >= 0 and values["kl"] >= -1e-6 and (not base or values["kl"] == 0),
               "invalid cross-entropy, forward KL or teacher reference")
    return np.asarray([[batch[domain][metric] for metric in METRICS] for domain in DOMAINS])


def admit_worker(receipt, seed, job, layout, authority, *, canary):
    fields = {
        "study": WORKER, "phase": "canary" if canary else "full", "seed": seed, "job": job,
        "model": MODEL, "revision": REVISION, "loss_words_exact": True, "adapter_weights_exact": True,
        "retained_batches_per_role": ROLE_BATCHES, "repeated_batch_indices": [0, ROLE_BATCHES - 1],
        "pins": layout["fit_pins"][str(seed)],
        "checkpoint_sha256": {arm: authority["fits"][str(seed)][arm]["checkpoints"] for arm in ARMS},
    }
    demand(JOB_ID.fullmatch(job) and set(receipt) == set(fields) | {"native_precision", "roles"}
           and all(type(receipt[k]) is type(v) and receipt[k] == v for k, v in fields.items()),
           "worker receipt differs from the registered native study, job or probe")
    frozen = {"gpu": GPU, "torch": "2.8.0+cu128", "cuda": "12.8", "logit_dtype": "bfloat16",
              "score_dtype": "float32", "physical_batch_size": 8, "sequence_width": 512,
              "kl_position_start": 0, "kl_position_stride": 4}
    precision = receipt["native_precision"]
    demand(set(precision) == set(frozen) | {"float32_matmul_precision", "matmul_allow_tf32"}
           and all(type(precision[k]) is type(v) and precision[k] == v for k, v in frozen.items())
           and precision["float32_matmul_precision"] in {"highest", "high", "medium"}
           and type(precision["matmul_allow_tf32"]) is bool, "worker model precision differs from the frozen read")
    if canary:
        demand(receipt["roles"] is None, "canary must contain no scores")
        return None

    out = {}
    demand(set(receipt["roles"]) == set(ROLES), "worker did not run the two independent batch roles")
    for role, batches in receipt["roles"].items():
        demand(type(batches) is list and len(batches) == ROLE_BATCHES, "worker has incomplete fixed batches")
        state_rows = {("pretrained", 0): []} | {(arm, age): [] for arm in ARMS for age in AGES}
        for batch in batches:
            demand(set(batch) == set(ARMS) | {"pretrained"}, "worker did not run all frozen states")
            state_rows["pretrained", 0].append(score_array(batch["pretrained"], base=True))
            for arm in ARMS:
                demand(set(batch[arm]) == set(map(str, AGES)), "worker reported different checkpoint ages")
                for age in AGES:
                    state_rows[arm, age].append(score_array(batch[arm][str(age)]))
        out[role] = {state: np.stack(rows) for state, rows in state_rows.items()}
    return out


def weighted(values):
    return np.average(values, axis=-2, weights=BATCHES)


def summary(values):
    by_domain = values.mean(axis=0)
    return {"all": dict(zip(METRICS, weighted(by_domain).tolist(), strict=True)),
            "by_domain": {name: dict(zip(METRICS, by_domain[i].tolist(), strict=True))
                          for i, name in enumerate(DOMAINS)}}


def paired_interval(delta, indices):
    return np.quantile(delta[indices].mean(axis=1), (.025, .975)).tolist()


def match_ages(roles, indices):
    observed = {arm: {age: float(weighted(roles["choose"][arm, age])[:, 0].mean()) for age in AGES} for arm in ARMS}
    lower = max(min(ages.values()) for ages in observed.values())
    upper = min(max(ages.values()) for ages in observed.values())
    result = {"choosing_role_common_observed_range": [lower, upper], "authorized": False}
    if lower >= upper:
        return result | {"status": "no_common_interior_range"}
    midpoint = (lower + upper) / 2
    ages = {arm: min(AGES, key=lambda age: (abs(observed[arm][age] - midpoint), age)) for arm in ARMS}
    chosen = {arm: observed[arm][age] for arm, age in ages.items()}
    result |= {"target_midpoint_ce": midpoint, "candidate_ages": ages, "chosen_role_ce": chosen}
    if (not all(lower <= value <= upper for value in chosen.values())
            or abs(chosen[ARMS[0]] - chosen[ARMS[1]]) > TOLERANCE):
        return result | {"status": "checkpoint_grid_miss"}
    verify = {arm: roles["verify"][arm, age] for arm, age in ages.items()}
    paired = weighted(verify[ARMS[0]] - verify[ARMS[1]])[:, 0]
    band = paired_interval(paired, indices)
    allowed = band[0] >= -TOLERANCE and band[1] <= TOLERANCE
    stock = roles["verify"]["pretrained", 0]
    return result | {"status": "verified" if allowed else "independent_role_miss", "authorized": allowed,
                     "unequal_exposure": ages[ARMS[0]] != ages[ARMS[1]],
                     "verify_linear_minus_silu_ce": float(paired.mean()), "verify_paired_batch_95": band,
                     "verify_role": {arm: summary(values) for arm, values in verify.items()},
                     "verify_role_vs_untouched": {arm: summary(values - stock) for arm, values in verify.items()}}


def summarize_fit(roles, indices):
    trajectories, endpoints = {}, {}
    for role, states in roles.items():
        stock = states["pretrained", 0]
        trajectories[role] = {"pretrained": summary(stock)} | {
            arm: {str(age): {"absolute": summary(states[arm, age]),
                            "vs_untouched": summary(states[arm, age] - stock)} for age in AGES} for arm in ARMS}
        endpoints[role] = {}
        for arm in ARMS:
            shift = states[arm, AGES[-1]] - states[arm, AGES[0]]
            endpoints[role][arm] = {"change_256_minus_64": summary(shift),
                                    "paired_batch_ce_95": paired_interval(weighted(shift)[:, 0], indices)}
    return {"trajectory": trajectories, "late_minus_early": endpoints, "equal_fit_match": match_ages(roles, indices)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--authority", required=True)
    parser.add_argument("--layout", nargs=2, metavar=("FILE", "SHA"), required=True)
    parser.add_argument("--canary", nargs=3, metavar=("FILE", "SHA", "JOB"), required=True)
    parser.add_argument("--fit", nargs=4, metavar=("SEED", "FILE", "SHA", "JOB"), action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    authority = pinned_json(args.authority, AUTHORITY_SHA256)
    layout = pinned_json(*args.layout)
    admit_layout(layout, authority)
    canary_path, canary_pin, canary_job = args.canary
    canary = pinned_json(canary_path, canary_pin)
    admit_worker(canary, SEEDS[0], canary_job, layout, authority, canary=True)
    jobs, fits, results = {canary_job}, {}, {}
    rng = np.random.Generator(np.random.PCG64(DRAW_SEED))
    indices = rng.integers(ROLE_BATCHES, size=(DRAW_COUNT, ROLE_BATCHES))
    for seed_text, path, stamp, job in args.fit:
        seed = int(seed_text)
        demand(seed in SEEDS and str(seed) not in fits and job not in jobs, "each of the three registered jobs is required once")
        report = pinned_json(path, stamp)
        arrays = admit_worker(report, seed, job, layout, authority, canary=False)
        demand(report["native_precision"] == canary["native_precision"], "full replay precision differs from the canary")
        results[str(seed)] = summarize_fit(arrays, indices)
        fits[str(seed)] = {"sha256": stamp, "job": job}
        jobs.add(job)
    demand(set(fits) == set(map(str, SEEDS)), "the three frozen fits must all complete")
    receipt = {"study": STUDY, **COMMON_PINS, "fits": fits, "layout_sha256": args.layout[1],
               "canary": {"sha256": canary_pin, "job": canary_job}, "native_precision": canary["native_precision"],
               "age_match_tolerance_nats": TOLERANCE, "bootstrap_draws": DRAW_COUNT, "bootstrap_seed": DRAW_SEED,
               "fit_results": results, "new_held_answers_scored": False}
    with args.out.open("xb") as output:
        output.write(canonical(receipt))


if __name__ == "__main__":
    main()
