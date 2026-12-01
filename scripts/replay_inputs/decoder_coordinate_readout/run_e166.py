"""Lock E166 development separately from its held optimizer comparison."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch

from coordinates import ROOT, ORIGINAL, PLAN, old, capture, value_matrix, encode, calibrate, fidelity, mapping, covariant_pair
import run as prior

SOURCES = ("PROTOCOL.md", "design.json", "coordinates.py", "run_e166.py")
SEEDS = old.SETUP["seed_pairs"]
EARLY = "early_post_switch_expected_nll"
RETAINED = "late_retained_expected_nll"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def emit(name, value):
    with (ROOT / "receipts" / name).open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def current_commitment():
    for file, expected in PLAN["e163_pins"].items():
        old.require(digest(ORIGINAL / file) == expected, "E163 code or outcome bytes changed")
    old.require(digest(ROOT / "design.json") == load(ROOT / "receipts" / "design-lock.json")["code_sha256"]["design.json"],
                  "E166 design changed")
    lock = load(ROOT / "receipts" / "design-lock.json")
    actual = {name: digest(ROOT / name) for name in SOURCES}
    old.require(actual == lock["code_sha256"], "E166 implementation changed after preregistration")
    prior_source = prior.architecture_pins()
    return {"code": actual, "e163": PLAN["e163_pins"], "decoder_inputs": prior.assert_checkpoints(),
            "decoder_implementation": prior_source}


def tensor_digest(model):
    result = sha256()
    for key, value in sorted(model.state_dict().items()):
        result.update(key.encode() + b"\0")
        result.update(value.detach().cpu().numpy().tobytes(order="C"))
    return result.hexdigest()


def collect(panel, projection):
    result = []
    for seed in SEEDS:
        model = old.load_decoder(seed, "K1", digest)
        before = tensor_digest(model)
        M, rank = value_matrix(model, projection)
        record = encode(model, panel, projection)
        old.require(before == tensor_digest(model), "frozen tensors changed during forward")
        result.append((record, M, {"seed": seed, "model_tensor_sha256": before, **rank}))
    return result


def check_causality(projection):
    panel = old.episode(PLAN["fixture"])
    ids = np.column_stack((np.full(len(panel.states), old.TASK_MARKER), panel.states[:, :-1]))
    t = 37
    altered = ids.copy()
    altered[:, t:] = (altered[:, t:] + 3) % old.N
    padded = ids.copy()
    padded[:, t:] = old.PAD_MARKER
    start = perf_counter()
    fixtures = []
    for seed in SEEDS:
        net = old.load_decoder(seed, "K1", digest)
        before = tensor_digest(net)
        M, matrix = value_matrix(net, projection)
        native, suffix, padding, prefix = (capture(net, item) for item in (ids, altered, padded, ids[:, :t]))
        short_abs = {}
        for key in native:
            v = native[key][:, :t]
            old.require(np.array_equal(v, suffix[key][:, :t]) and np.array_equal(v, padding[key][:, :t]),
                        "future source token or padding changed an earlier value")
            delta = float(np.max(np.abs(v - prefix[key])))
            old.require(delta <= PLAN["short_prefix_tolerance"], "short prefix value differs")
            short_abs[key] = delta
        record = encode(net, panel, projection)
        scale = calibrate(record)
        z, _, original_cov, checks = fidelity(record, panel, M, scale)
        _, analytic, A, _ = mapping(record, M, scale)
        labels = panel.states[:, 1:].copy()
        clipped = 13
        labels[:, clipped] = (labels[:, clipped] + 1) % old.N
        edited_cov, _ = covariant_pair(record["stock"], z, analytic, labels, A)
        original_iso = old.online(record["stock"], z, panel.states[:, 1:], PLAN["step"], PLAN["decay"])
        edited_iso = old.online(record["stock"], z, labels, PLAN["step"], PLAN["decay"])
        frozen = old.softmax(record["stock"].astype(np.float64))
        old.require(np.array_equal(original_iso[:, 0], original_cov[:, 0]) and
                    np.array_equal(original_cov[:, 0], frozen[:, 0]), "initial logits differ")
        for original, edited in ((original_cov, edited_cov), (original_iso, edited_iso)):
            old.require(np.array_equal(original[:, :clipped + 1], edited[:, :clipped + 1]),
                        "current label appears before prediction")
            old.require(not np.array_equal(original[:, clipped + 1], edited[:, clipped + 1]),
                        "label fixture fails to exercise the next state")
        old.require(before == tensor_digest(net), "fixture changed frozen tensors")
        fixtures.append({"seed": seed, "matrix": matrix, "short_prefix_max_abs": short_abs, "covariance": checks})
    elapsed = perf_counter() - start
    projected = 3 * elapsed * PLAN["held"]["episodes"] / PLAN["fixture"]["episodes"] + 5.0
    old.require(projected < PLAN["profile_seconds"], "held CPU projection exceeds fixed deadline")
    return {"generated_stats": fixtures, "all_future_padding_checks_exact": True,
            "reveal_after_predict_exact": True, "projected_held_seconds": projected, "fixture_seconds": elapsed}


def choices_dev(panel, evidence):
    truth = panel.emissions()
    grid = []
    for rate in old.SETUP["learning_rates"]:
        for decay in old.SETUP["decays"]:
            risks = []
            for record, _, _ in evidence:
                p = old.online(record["stock"], record["native"], panel.states[:, 1:], rate, decay)
                row = prior.select_metrics(p, truth, panel)
                risks.append(float(0.5 * (row[EARLY].mean() + row[RETAINED].mean())))
            grid.append({"rate": rate, "decay": decay, "objective": float(np.mean(risks))})
    return min(grid, key=lambda item: item["objective"]), grid


def run_dev():
    start = perf_counter()
    before = current_commitment()
    frozen_seeds = {spec["seed"] for spec in old.SETUP["cohorts"].values()}
    new_seeds = {PLAN[phase]["seed"] for phase in ("fixture", "dev", "held")}
    old.require(len(new_seeds) == 3 and not new_seeds & frozen_seeds, "seed domains overlap E163")
    projection = old.fixed_projection()
    check = check_causality(projection)
    dev = old.episode(PLAN["dev"])
    records = collect(dev, projection)
    scale_by_seed = {}
    fidelity_by_seed = {}
    for evidence, M, matrix in records:
        scale = calibrate(evidence)
        _, _, _, detail = fidelity(evidence, dev, M, scale)
        old.require(abs(detail["support_mean_squared_norm"] - detail["native_mean_squared_norm"]) <= 1e-12,
                    "development second moment does not match")
        scale_by_seed[matrix["seed"]] = scale
        fidelity_by_seed[matrix["seed"]] = {**matrix, **detail}
    chosen, grid = choices_dev(dev, records)
    old.require(before == current_commitment(), "source or checkpoint changed during development")
    result = {
        "commitments": before, "fixtures": check, "development_fidelity": fidelity_by_seed,
        "projection_sha256": sha256(projection.astype("<f8").tobytes()).hexdigest(),
        "dev_ids_private": prior.ids(dev), "dev_cohort": prior.panel_summary(dev),
        "rms_scales_unlabeled_development": scale_by_seed,
        "value_scalar_sensitivity_selected": chosen, "value_scalar_sensitivity_grid": grid,
        "held_generated": False, "elapsed_seconds": perf_counter() - start,
        "runtime": prior.runtime(),
    }
    emit("development.json", result)
    print(json.dumps({"held_generated": False, "development_seconds": result["elapsed_seconds"],
                      "projected_held_seconds": check["projected_held_seconds"],
                      "value_scalar_sensitivity_selected": chosen,
                      "actual_map_ranks": [value["rank"] for value in fidelity_by_seed.values()]}, sort_keys=True))


def decide(contrasts):
    dense = contrasts["native minus dense"][EARLY]
    direct = contrasts["support minus native"]
    diff = direct[EARLY]
    stop = direct[RETAINED]
    dense_gate = {"positive_practical_excess": dense["delta"] >= PLAN["dense_gap_minimum_nats"],
                  "paired_lower_above_zero": dense["ci95"][0] > 0,
                  "dense_favorable_in_two_seeds": dense["favorable_seeds"] >= 2}
    difference = {"improvement_at_least_floor": diff["delta"] <= -PLAN["early_improvement_minimum_nats"],
                  "paired_upper_below_zero": diff["ci95"][1] < 0,
                  "support_favorable_in_two_seeds": diff["favorable_seeds"] >= 2,
                  "retained_noninferiority": stop["ci95"][1] <= PLAN["retained_upper_limit_nats"]}
    ratio = -diff["delta"] / dense["delta"] if all(dense_gate.values()) else None
    enough = ratio is not None and ratio >= PLAN["required_closure_fraction"]
    return {"replicated_dense_gap_gate": dense_gate, "equal_information_support_gate": difference,
            "closure_fraction": ratio, "required_closure_met": enough,
            "passed": enough and all(difference.values())}


def run_held():
    start = perf_counter()
    sealed_path = ROOT / "receipts" / "development.json"
    development = load(sealed_path)
    old.require(not development["held_generated"] and development["commitments"] == current_commitment(),
                "held source does not match the development seal")
    old.require(development["runtime"] == prior.runtime(), "runtime differs")
    projection = old.fixed_projection()
    old.require(sha256(projection.astype("<f8").tobytes()).hexdigest() == development["projection_sha256"],
                "fixed projection changed")
    panel = old.episode(PLAN["held"])
    keys = prior.ids(panel)
    old.require(not set(keys) & set(development["dev_ids_private"]), "held and dev episodes overlap")
    collection = collect(panel, projection)
    labels, truth = panel.states[:, 1:], panel.emissions()
    replayed = {}
    fidelity_data = {}
    retuned = development["value_scalar_sensitivity_selected"]
    for evidence, M, matrix in collection:
        seed = str(matrix["seed"])
        old.require(matrix["model_tensor_sha256"] == development["development_fidelity"][seed]["model_tensor_sha256"],
                    "loaded fingerprint changed after development")
        scaler = development["rms_scales_unlabeled_development"][seed]
        z, native, covariance, flags = fidelity(evidence, panel, M, scaler)
        held = {
            "native": native, "support": old.online(evidence["stock"], z, labels, PLAN["step"], PLAN["decay"]),
            "covariant": covariance,
            "dense": old.online(evidence["stock"], evidence["dense"], labels, PLAN["step"], PLAN["decay"]),
            "frozen": old.softmax(evidence["stock"].astype(np.float64)),
            "value-retuned": old.online(evidence["stock"], evidence["native"], labels, retuned["rate"], retuned["decay"]),
        }
        for name, p in held.items():
            old.require(np.array_equal(p[:, 0], held["frozen"][:, 0]), "held initial logits differ")
            replayed.setdefault(name, []).append(prior.select_metrics(p, truth, panel))
        fidelity_data[seed] = {**matrix, **flags}
    means, contrasts = {}, {}
    metrics = tuple(replayed["native"][0])
    tables = {method: {m: np.stack([record[m] for record in rows]) for m in metrics}
              for method, rows in replayed.items()}
    for method, values in tables.items():
        means[method] = {m: float(v.mean()) for m, v in values.items()}
    rng = np.random.default_rng(PLAN["paired_interval_seed"])
    for a, b in (("native", "dense"), ("support", "native"), ("covariant", "native"),
                 ("support", "dense"), ("support", "value-retuned"), ("value-retuned", "native")):
        contrasts[f"{a} minus {b}"] = {
            k: prior.interval(tables[a][k] - tables[b][k], rng, lower_is_better=not (
                (a, b) == ("native", "dense") or k.endswith("accuracy")))
            for k in metrics
        }
    total = perf_counter() - start + development["elapsed_seconds"]
    old.require(total <= PLAN["budget_seconds"], "CPU wall budget exceeded")
    old.require(current_commitment() == development["commitments"], "source changed during held run")
    report = {
        "development_receipt_sha256": digest(sealed_path),
        "held_episode_identity_sha256": sha256("".join(keys).encode()).hexdigest(),
        "cohort": prior.panel_summary(panel), "held_feature_and_covariance_fidelity": fidelity_data,
        "means": means, "paired_intervals": contrasts, "gate": decide(contrasts),
        "total_dev_plus_held_seconds": total, "original_e163_preserved": True,
    }
    emit("held.json", report)
    print(json.dumps({"gate": report["gate"], "total_seconds": total,
                      "held_episodes": report["cohort"]["episodes"]}, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "held"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "dev":
        run_dev()
    else:
        run_held()
