"""Grade the sealed publisher-test WikiSQL Flash edge replay in owner custody."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

import materialize_held as handoff

sys.path.insert(0, str(handoff.frozen.FALLBACK.parent / "wikisql_residual_patch"))
from reduce_edge import dose, dose_stats  # noqa: E402


STUDY = "kam-wikisql-official-test-held-flash-edges-v1"
STOCK_STUDY = "kam-wikisql-official-test-held-flash-stock-v1"
SCHEMA = "kam-wikisql-held-flash-edge-owner-grade-v1"
PROTOCOL_SHA256 = "f4090c859195a9eb4e00eea223d5c7830a1e81d76993a12d359c600252c3e842"
DEVELOPMENT_SHA256 = "c00bb2b9d1bacd0f92c36ccb5b7719b394b16b95ecd27af444beb491863c07e8"
FITS = {
    731201: ("b77731adf8af396e224e9ea54d04a17210d9cc9e9ad22ffdf431ff255db5ff16",
             "7583054f8ca37b2235ec6e74ee3ee07e4e505f5cefc038aa94d8fbc57bcd2a67"),
    731211: ("769708984aa8ae1254383f9980c2abf12c7553ef0752cadb27d6025da8d5f091",
             "8ee3b7f2d0ddf3e9869596a7eb08b620a66c2db897b1a766d27092fbdd313d4b"),
    731221: ("9304721ba330aa5b91d65abdede8da76bd63080a8f922c2acf7b95fb1acae984",
             "4968a8d202f11293c2b7667b0c03b34394c40da817fbc841d96e1c7648cf1e19"),
}
WORLDS = ("factual", "changed", "sham")
STOCK, REMOVAL, ROTATED, BACKGROUND = "flash", "flash_removal", "flash_sham", "flash_background"
ARMS = (STOCK, REMOVAL, ROTATED, BACKGROUND)
LAYERS = tuple(range(32))
PRIMARY = "evidence_removal_loss_beyond_rotated_sham"
CONTRASTS = {PRIMARY: (ROTATED, REMOVAL), "evidence_removal_loss_from_stock": (STOCK, REMOVAL),
             "rotated_sham_loss_from_stock": (STOCK, ROTATED), "background_loss_from_stock": (STOCK, BACKGROUND),
             "evidence_removal_loss_beyond_background": (BACKGROUND, REMOVAL)}
DRAW_SEED, DRAWS = 738139, 20_000
PRACTICAL = .20
TAPE_FIELDS = {"study", "phase", "seed", "array_index", "job_id", "paired_components", "source_capacity_sha256",
               "handoff_sha256", "wire_sha256", "geometry_sha256", "development_receipt_sha256", "protocol_sha256",
               "adapter_sha256", "source_checkpoint_sha256", "stock_logits_exact", "stock_margins_exact",
               "same_value_replay_exact", "same_value_replay_components", "worlds_per_case", "mirrors_per_world",
               "layers", "records", "stock_reference_sha256"}
STOCK_IDENTITIES = {"seed", "array_index", "job_id", "paired_components", "source_capacity_sha256", "handoff_sha256",
                    "wire_sha256", "geometry_sha256", "development_receipt_sha256", "protocol_sha256", "adapter_sha256",
                    "source_checkpoint_sha256", "worlds_per_case", "mirrors_per_world"}


def require(test, message):
    if not test:
        raise ValueError(message)


def owned_mode(path, mode):
    handoff.frozen.owner_mode(path, mode)
    require(path.stat().st_uid == os.geteuid(), "the held key and reader tapes require owner custody")


def sealed_json(path, pin):
    owned_mode(path, 0o600)
    require(path.is_file(), "held authority must be a regular file")
    raw = path.read_bytes()
    require(handoff.is_digest(pin) and sha256(raw).hexdigest() == pin, f"unexpected file digest for {path.name}")
    return json.loads(raw)


def admissible_pair(values):
    return (type(values) is list and len(values) == 2
            and all(type(value) in (int, float) and math.isfinite(value) for value in values))


def verify_worker(tape, index, cases, root_pin, manifest):
    seed = tuple(FITS)[index]
    files = manifest["files_sha256"]
    adapter, source = FITS[seed]
    matched = {"study": STUDY, "phase": "full", "seed": seed, "array_index": index, "paired_components": len(cases),
               "source_capacity_sha256": handoff.CAPACITY_SHA256, "handoff_sha256": root_pin,
               "wire_sha256": files[handoff.WORKER_WIRE], "geometry_sha256": files[handoff.WORKER_GEOMETRY],
               "development_receipt_sha256": DEVELOPMENT_SHA256, "protocol_sha256": PROTOCOL_SHA256,
               "adapter_sha256": adapter, "source_checkpoint_sha256": source, "layers": list(LAYERS),
               "worlds_per_case": 3, "mirrors_per_world": 2, "same_value_replay_components": 1}
    flags = ("stock_logits_exact", "stock_margins_exact", "same_value_replay_exact")
    require(set(tape) == TAPE_FIELDS and all(tape.get(key) == value for key, value in matched.items())
            and all(tape.get(key) is True for key in flags) and str(tape["job_id"]).isdecimal()
            and handoff.is_digest(tape["stock_reference_sha256"])
            and len(tape["records"]) == len(cases), "incomplete or unauthorized held Flash worker receipt")
    for row, case in zip(tape["records"], cases, strict=True):
        require(set(row) == {"id", "width", "worlds"} and row["id"] == case["id"]
                and row["width"] == case["width"] and len(row["worlds"]) == len(WORLDS),
                "held worker case order, width or opaque world index changed")
        for world in row["worlds"]:
            require(set(world) == {"margins", "audit"} and set(world["margins"]) == set(ARMS)
                    and all(admissible_pair(pair) for pair in world["margins"].values())
                    and set(world["audit"]) == set(ARMS[1:])
                    and all(len(sites) == len(LAYERS) for sites in world["audit"].values()),
                    "a blinded worker world is missing finite mirrors or registered local audits")


def verify_stock(stock, tape):
    require(set(stock) == STOCK_IDENTITIES | {"study", "records"} and stock["study"] == STOCK_STUDY
            and all(stock[key] == tape[key] for key in STOCK_IDENTITIES)
            and len(stock["records"]) == len(tape["records"]), "unhooked stock authority or roster differs")
    for reference, record in zip(stock["records"], tape["records"], strict=True):
        require(set(reference) == {"id", "width", "worlds"} and reference["id"] == record["id"]
                and reference["width"] == record["width"] and len(reference["worlds"]) == len(WORLDS),
                "unhooked stock world order differs")
        for values, patched in zip(reference["worlds"], record["worlds"], strict=True):
            require(admissible_pair(values) and all(float(a).hex() == float(b).hex()
                                                   for a, b in zip(values, patched["margins"][STOCK], strict=True)),
                    "hooked stock margins disagree with the sealed unhooked reference")


def load_owner_stage(root, root_pin, stage, worker_pins, *, expected=handoff.frozen.REQUIRED):
    owned_mode(root, 0o700)
    cases = handoff.load_worker(root, root_pin, expected=expected)
    manifest = sealed_json(root / handoff.MANIFEST, root_pin)
    owned_mode(stage, 0o700)
    require(set(worker_pins) == set(FITS), "the exact three independently supplied worker file pins are required")
    tapes = []
    for index, (seed, pin) in enumerate(worker_pins.items()):
        require(seed == tuple(FITS)[index], "worker pins must be passed in the frozen seed order")
        worker = stage / f"held-flash-{seed}"
        owned_mode(worker, 0o700)
        tape = sealed_json(worker / f"held-flash-{seed}.private.json", pin)
        verify_worker(tape, index, cases, root_pin, manifest)
        stock = sealed_json(worker / f"held-flash-stock-{seed}.private.json", tape["stock_reference_sha256"])
        verify_stock(stock, tape)
        tapes.append(tape)
    require(len({str(tape["job_id"]) for tape in tapes}) == len(FITS), "each fit needs a distinct native worker job")

    # Only after all worker bytes and control receipts authenticate does the owner open orientation.
    owned_mode(root / "owner", 0o700)
    orientation_name = handoff.OWNER_ORIENTATION
    orientation = sealed_json(root / "owner" / orientation_name, manifest["files_sha256"][orientation_name])
    handoff.validate_orientation(orientation, [case["id"] for case in cases])
    for row in orientation["rows"]:
        require(all(type(value) is int for world in row["worlds"] for value in world["expected"]),
                "orientation labels must be literal option indices")
    return cases, tapes, orientation["rows"], manifest


def oriented(tapes, orientation, arm):
    """Apply private expected labels to the raw B-minus-A margins at each opaque world index."""
    tables = []
    for tape in tapes:
        fit = []
        for record, key in zip(tape["records"], orientation, strict=True):
            indexed = {world["role"]: (index, world["expected"]) for index, world in enumerate(key["worlds"])}
            fit.append([[(2 * target - 1) * score for target, score in
                         zip(expected, record["worlds"][index]["margins"][arm], strict=True)]
                        for index, expected in (indexed[role] for role in WORLDS)])
        tables.append(fit)
    return np.asarray(tables, dtype=np.float64)


def counts(observations):
    grouped = observations.reshape(len(FITS), -1)
    return {"correct": int(grouped.sum()), "denominator": int(grouped.size),
            "correct_by_seed": grouped.sum(axis=1).tolist(), "denominator_per_seed": grouped.shape[1]}


def estimate(per_fit, draws):
    question = per_fit.mean(axis=0)
    return {"mean": float(question.mean()), "mean_by_seed": per_fit.mean(axis=1).tolist(),
            "paired_95_interval": np.quantile(question[draws].mean(axis=1), (.025, .975)).tolist()}


def summarize_scores(panel, draws):
    strict = (panel > 0).all(axis=3)
    return {"strict_factual_changed_joint": counts(strict[:, :, :2].all(axis=2)),
            "strict_all_worlds_joint": counts(strict.all(axis=2)),
            "mean_gold_margin_factual_changed": estimate(panel[:, :, :2].mean(axis=(2, 3)), draws),
            "worlds": {role: {"strict_both_mirrors": counts(strict[:, :, index]),
                              "strict_individual_mirrors": counts(panel[:, :, index] > 0),
                              "ties_by_seed": (panel[:, :, index] == 0).sum(axis=(1, 2)).tolist(),
                              "gold_oriented_margin": estimate(panel[:, :, index].mean(axis=2), draws)}
                       for index, role in enumerate(WORLDS)},
            "strict_author_original_answer": {"factual": counts(strict[:, :, 0]), "same_answer": counts(strict[:, :, 2]),
                                              "stale_author_answer_on_changed": counts((panel[:, :, 1] < 0).all(axis=2))}}


def stock_gate(stock):
    joint = stock["strict_factual_changed_joint"]
    checks = {"joint_pooled_at_least_60_percent": 100 * joint["correct"] >= 60 * joint["denominator"],
              "joint_each_fit_at_least_50_percent": all(100 * value >= 50 * joint["denominator_per_seed"]
                                                        for value in joint["correct_by_seed"])}
    for role in WORLDS[:2]:
        count = stock["worlds"][role]["strict_both_mirrors"]
        checks[f"{role}_pooled_at_least_60_percent"] = 100 * count["correct"] >= 60 * count["denominator"]
    return {"passed": all(checks.values()), "checks": checks}


def summarize_dose(tapes, cases):
    shape = (len(FITS), len(cases), len(WORLDS), len(LAYERS), 2)
    arrays = {name: np.empty(shape, dtype=bool if name.endswith("within") or name.endswith("feasible") else float)
              for name in ("issued", "local_target", "treatment_issued", "local_dose_within", "local_result_norm_within",
                           "local_real_geometry_feasible", "local_cosine_to_target_displacement")}
    for fit, tape in enumerate(tapes):
        for query, (record, case) in enumerate(zip(tape["records"], cases, strict=True)):
            receivers = case["width"] - case["receiver"]
            for index, world in enumerate(record["worlds"]):
                for layer in LAYERS:
                    key = (fit, query, index, layer)
                    direct = dose(world["audit"][REMOVAL][layer], receivers, False)
                    dose(world["audit"][BACKGROUND][layer], receivers, False)
                    arrays["treatment_issued"][key] = direct["issued"]
                    for name, values in dose(world["audit"][ROTATED][layer], receivers, True).items():
                        arrays[name][key] = values
    return {"all_worlds": dose_stats(arrays),
            "by_layer": {str(layer): dose_stats({name: value[:, :, :, layer] for name, value in arrays.items()})
                         for layer in LAYERS},
            "all_layer_dose_matched_families": int(arrays["local_dose_within"].all(axis=(0, 2, 3, 4)).sum()),
            "all_layer_result_norm_matched_families": int(arrays["local_result_norm_within"].all(axis=(0, 2, 3, 4)).sum()),
            "scope": "each sham's own-layer local counterfactual dose and separate issued cross-arm dose"}


def grade(root, root_pin, stage, worker_pins, *, expected=handoff.frozen.REQUIRED):
    cases, tapes, orientation, manifest = load_owner_stage(root, root_pin, stage, worker_pins, expected=expected)
    draws = np.random.default_rng(DRAW_SEED).integers(expected, size=(DRAWS, expected))
    scores = {STOCK: summarize_scores(oriented(tapes, orientation, STOCK), draws)}
    gate = stock_gate(scores[STOCK])
    pins = {name: manifest["files_sha256"][name] for name in
            (handoff.WORKER_WIRE, handoff.WORKER_GEOMETRY, handoff.OWNER_ORIENTATION)}
    result = {"study": SCHEMA, "protocol_sha256": PROTOCOL_SHA256, "development_receipt_sha256": DEVELOPMENT_SHA256,
              "source_capacity_sha256": handoff.CAPACITY_SHA256, "handoff_sha256": root_pin, "source_files_sha256": pins,
              "worker_tape_sha256_by_seed": {str(seed): pin for seed, pin in worker_pins.items()},
              "workers": [{key: tape[key] for key in ("seed", "array_index", "job_id", "adapter_sha256",
                                                        "source_checkpoint_sha256", "same_value_replay_components", "stock_reference_sha256")}
                          for tape in tapes],
              "paired_components": expected, "fixed_seeds": list(FITS), "worlds_per_case": 3, "mirrors_per_world": 2,
              "source_orientation_audit": {"unique_families": expected, "mirrors_reverse_option_indices": expected,
                                           "changed_world_reverses_factual_answer": expected,
                                           "same_answer_world_preserves_factual_author_orientation": expected,
                                           "author_answer_role": "factual and same-answer world use the publisher answer; changed uses the audited edited answer"},
              "fidelity": {"stock_logits_exact_all_cases": True, "stock_margins_exact_all_cases": True,
                           "signed_zero_aware_unhooked_stock_match_all_cases": True,
                           "same_value_replay_exact_first_case_per_fit": True, "all_workers_authenticated_before_orientation": True},
              "bootstrap": {"paired_whole_family_draws": DRAWS, "seed": DRAW_SEED, "interval": "percentile 95%",
                            "training_seeds": "three fixed fitted models", "primary_family": [PRIMARY]},
              "stock_competence": gate, "scores": scores, "treatment_interpreted": gate["passed"]}
    if not gate["passed"]:
        return result | {"decision": "stop_held_stock_competence"}

    panels = {arm: oriented(tapes, orientation, arm) for arm in ARMS}
    scores.update({arm: summarize_scores(panels[arm], draws) for arm in ARMS[1:]})
    contrasts = {}
    for name, (a, b) in CONTRASTS.items():
        delta = panels[a] - panels[b]
        contrasts[name] = {"factual_and_changed": estimate(delta[:, :, :2].mean(axis=(2, 3)), draws),
                           "worlds": {role: estimate(delta[:, :, index].mean(axis=2), draws)
                                      for index, role in enumerate(WORLDS)}}
    effect = contrasts[PRIMARY]["factual_and_changed"]
    test = {"mean_at_least_0p20_logits": effect["mean"] >= PRACTICAL,
            "paired_interval_above_zero": effect["paired_95_interval"][0] > 0,
            "positive_in_all_three_fixed_fits": all(value > 0 for value in effect["mean_by_seed"])}
    return result | {"decision": "held_primary_pass" if all(test.values()) else "held_primary_miss",
                     "primary_check": test, "contrasts": contrasts, "geometric_sham_audit": summarize_dose(tapes, cases),
                     "background_scope": "secondary specificity comparison at matched sender token count"}


def parse_worker_pins(arguments):
    result = {}
    for arg in arguments:
        seed, delimiter, pin = arg.partition("=")
        require(delimiter and seed.isdecimal() and int(seed) in FITS and int(seed) not in result
                and handoff.is_digest(pin), "use three unique tape pins in SEED=SHA256 format")
        result[int(seed)] = pin
    require(set(result) == set(FITS), "supply every fixed-seed worker tape pin")
    return {seed: result[seed] for seed in FITS}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("handoff", "stage", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--handoff-sha256", required=True)
    parser.add_argument("--tape-sha256", required=True, action="append")
    args = parser.parse_args()
    protocol = Path(__file__).with_name("HELD_PROTOCOL.md")
    handoff.frozen.require_pin(protocol, PROTOCOL_SHA256)
    worker_pins = parse_worker_pins(args.tape_sha256)
    result = grade(args.handoff, args.handoff_sha256, args.stage, worker_pins)
    with args.out.open("x") as handle:
        json.dump(result, handle, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
