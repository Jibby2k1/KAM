"""Lock E163 development before generating or scoring the held streams."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from collections import Counter
import json
import platform
import sys

import numpy as np
import torch

from experiment import (
    ROOT, REPO, MODELS, SETUP, STEPS, N, TASK_MARKER, PAD_MARKER, require, softmax,
    episode, fixed_projection, load_decoder, one_forward, encode, online, exact_bayes,
    enumeration_reference,
)

SOURCE_FILES = ("PROTOCOL.md", "design.json", "experiment.py", "run.py")
DECODER_SOURCE_MANIFEST = MODELS / "manifest.json"
METHODS = ("K1-route-online", "K1-dense-online", "K1-frozen", "T1-dense-online", "T1-frozen")
BOUNDED_PROFILE_SECONDS = 300.0
PAD_TOLERANCE = 3e-5


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def outfile(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def ids(panel):
    rows = []
    for i in range(len(panel.states)):
        line = np.concatenate((panel.states[i], panel.first_map[i], panel.second_map[i], panel.switches[i:i+1]))
        rows.append(sha256(line.astype("<i8").tobytes()).hexdigest())
    require(len(rows) == len(set(rows)), "duplicate generated episode identity")
    return rows


def architecture_pins():
    manifest = load(DECODER_SOURCE_MANIFEST)
    pins = manifest["sources"]
    for filename, expected in pins.items():
        require(digest(REPO / filename) == expected, "frozen decoder source changed")
    return pins


def select_metrics(p, truth, panel):
    require(np.isfinite(p).all() and np.all(p > 0), "predictive probabilities invalid")
    require(np.max(np.abs(p.sum(axis=-1) - 1.0)) <= 2e-12, "predictive probabilities unnormalized")
    logp = np.log(p)
    nll = -(truth * logp).sum(axis=-1)
    sampled = -np.take_along_axis(logp, panel.states[:, 1:, None], axis=-1)[:, :, 0]
    chosen = np.abs(p - p.max(axis=-1, keepdims=True)) <= 1e-14
    accuracy = (truth * chosen).sum(axis=-1) / chosen.sum(axis=-1)
    shifted = np.flatnonzero(panel.switches >= 0)
    unchanged = np.flatnonzero(panel.switches < 0)
    early = panel.switches[shifted, None] + np.arange(SETUP["switch_window"])
    late = slice(-SETUP["retained_window"], None)
    return {
        "early_post_switch_expected_nll": nll[shifted[:, None], early].mean(axis=1),
        "late_retained_expected_nll": nll[unchanged, late].mean(axis=1),
        "all_expected_nll": nll.mean(axis=1),
        "all_sampled_nll": sampled.mean(axis=1),
        "all_expected_tie_averaged_accuracy": accuracy.mean(axis=1),
    }


def panel_summary(panel):
    ids_count = np.sum(np.eye(N, dtype=np.int16)[panel.states[:, :-1]], axis=1)
    true_labels = panel.emissions().argmax(axis=-1)
    changed = panel.switches >= 0
    fresh = np.sum((ids_count > 0), axis=1)
    return {
        "episodes": len(panel.states), "scheduled_switches": int(changed.sum()), "retained": int((~changed).sum()),
        "switch_counts": {int(t): int(n) for t, n in Counter(panel.switches[changed].tolist()).items()},
        "coincident_redraws": int((changed & np.all(panel.first_map == panel.second_map, axis=1)).sum()),
        "noise_probability": panel.spec["noise"],
        "distinct_source_symbols_per_episode_min": int(fresh.min()),
        "distinct_source_symbols_per_episode_mean": float(fresh.mean()),
        "first_source_occurrences_total": int(fresh.sum()),
        "repeated_source_occurrences_total": int(ids_count.sum() - fresh.sum()),
        "true_permutation_successor_observed_rate": float(np.mean(true_labels == panel.states[:, 1:])),
        "tied_uniform_expected_accuracy": 1 / N,
        "uniform_expected_nll": float(np.log(N)),
    }


def pack_replay(panel, basis):
    encoded, accounting = [], {}
    for seed in SETUP["seed_pairs"]:
        this_seed = {}
        for arch in ("K1", "T1"):
            start = perf_counter()
            net = load_decoder(seed, arch, digest)
            this_seed[arch], geom = encode(net, panel.states, basis)
            accounting[f"{arch}-{seed}"] = {
                "feature_norms": geom, "cpu_model_load_and_encoding_seconds": perf_counter() - start,
                "stored_parameters": sum(x.numel() for x in net.parameters()),
            }
        encoded.append(this_seed)
    for seed in SETUP["seed_pairs"]:
        a, b = (accounting[f"{arch}-{seed}"]["stored_parameters"] for arch in ("K1", "T1"))
        require(abs(a - b) / max(a, b) < 0.005, "stored decoder parameter matching changed")
    return encoded, accounting


def fixture(basis):
    small = episode({"seed": SETUP["exact_layout_fixture_seed"], "episodes": 2,
                     "noise": 0.20, "switches": [2, 4, 5]}, 8)
    reference = enumeration_reference(small)
    numer = exact_bayes(small)
    enumeration_error = float(np.max(np.abs(reference - numer)))
    require(enumeration_error <= 1e-12, "Bayesian count enumeration mismatch")
    future_edit = small.states.copy()
    future_edit[:, 4:] = (1 + future_edit[:, 4:]) % N
    changed_panel = type(small)(future_edit, small.first_map, small.second_map, small.switches, small.spec)
    require(np.array_equal(exact_bayes(changed_panel)[:, :3], numer[:, :3]), "exact count responds before label arrival")

    layout = episode({"seed": SETUP["exact_layout_fixture_seed"] + 1, "episodes": 8,
                      "noise": 0.14, "switches": [28, 36, 44]})
    ids_tensor = np.column_stack((np.full(len(layout.states), TASK_MARKER), layout.states[:, :-1]))
    cut = 37
    future_only = ids_tensor.copy()
    future_only[:, cut:] = (future_only[:, cut:] + 2) % N
    padded_right = ids_tensor.copy()
    padded_right[:, cut:] = PAD_MARKER
    errors = {}
    for seed in SETUP["seed_pairs"]:
        for arch in ("K1", "T1"):
            net = load_decoder(seed, arch, digest)
            ref = one_forward(net, ids_tensor)
            short = one_forward(net, ids_tensor[:, :cut])
            altered = one_forward(net, future_only)
            padded = one_forward(net, padded_right)
            differences = {}
            for feature in ref:
                expect = ref[feature][:, :cut]
                require(np.array_equal(expect, altered[feature][:, :cut]), "frozen feature sees an unseen future token")
                require(np.array_equal(expect, padded[feature][:, :cut]), "frozen feature sees right-side padding")
                difference = float(np.max(np.abs(expect - short[feature])))
                require(difference <= PAD_TOLERANCE, "short-prefix fidelity exceeds fixed tolerance")
                differences[feature] = difference
            errors[f"{arch}-{seed}"] = differences

    features, _ = encode(load_decoder(SETUP["seed_pairs"][0], "K1", digest), layout.states, basis)
    expected = softmax(features["logits"].astype(np.float64))
    target = layout.states[:, 1:].copy()
    cut_label = 21
    target[:, cut_label] = (target[:, cut_label] + 1) % N
    all_head = {}
    for arm in ("route", "dense"):
        baseline = online(features["logits"], features[arm], layout.states[:, 1:], 0.5, 0.96)
        edited = online(features["logits"], features[arm], target, 0.5, 0.96)
        require(np.array_equal(baseline[:, :cut_label + 1], edited[:, :cut_label + 1]),
                "online head prediction is contaminated by unrevealed label")
        require(not np.array_equal(baseline[:, cut_label + 1], edited[:, cut_label + 1]),
                "fixture mutation did not change the following update")
        require(np.array_equal(baseline[:, 0], expected[:, 0]), "online initial logits differ from frozen base")
        all_head[arm] = baseline[:, 0]
    require(np.array_equal(all_head["route"], all_head["dense"]), "matched K1 heads do not have the same start")

    t0 = perf_counter()
    encode(load_decoder(SETUP["seed_pairs"][0], "K1", digest), layout.states, basis)
    encode(load_decoder(SETUP["seed_pairs"][0], "T1", digest), layout.states, basis)
    pair = perf_counter() - t0
    t0 = perf_counter()
    exact_bayes(layout)
    count_time = perf_counter() - t0
    cases = sum(v["episodes"] for k, v in SETUP["cohorts"].items() if k != "dev")
    predicted = 2 * (cases / len(layout.states) * (len(SETUP["seed_pairs"]) * pair + count_time)) + 20.0
    require(predicted <= BOUNDED_PROFILE_SECONDS, "held runtime estimate exceeds the prespecified ceiling")
    return {
        "exact_bayes_enumeration_max_abs_probability_error": enumeration_error,
        "same_shape_future_and_padding_perturbation_exact": True,
        "matched_zero_head_logits_equal": True,
        "per_seed_short_prefix_max_abs_error": errors,
        "short_prefix_absolute_tolerance": PAD_TOLERANCE,
        "predict_before_label_update_verified": True,
        "profile_small_pair_seconds": pair, "profile_small_count_seconds": count_time,
        "estimated_held_seconds_with_slack": predicted,
    }


def benchmark_dev():
    start = perf_counter()
    architecture = architecture_pins()
    basis = fixed_projection()
    fixture_checks = fixture(basis)
    require(not (ROOT / "receipts" / "held-outcome.json").exists(), "held outcome predates selection seal")
    dev = episode(SETUP["cohorts"]["dev"])
    features, timings = pack_replay(dev, basis)
    true = dev.emissions()
    objective = []
    for rate in SETUP["learning_rates"]:
        for decay in SETUP["decays"]:
            by_seed = []
            for seed in features:
                res = seed["K1"]
                for arm in ("route", "dense"):
                    p = online(res["logits"], res[arm], dev.states[:, 1:], rate, decay)
                    summaries = select_metrics(p, true, dev)
                    by_seed.append(0.5 * (summaries["early_post_switch_expected_nll"].mean() +
                                          summaries["late_retained_expected_nll"].mean()))
            objective.append({"rate": rate, "decay": decay, "loss": float(np.mean(by_seed))})
    selection = min(objective, key=lambda cand: cand["loss"])
    checkpins = assert_checkpoints()
    report = {
        "source_commitments_sha256": {name: digest(ROOT / name) for name in SOURCE_FILES},
        "frozen_checkpoint_sha256": checkpins, "original_decoder_source_sha256": architecture,
        "original_decoder_manifest_sha256": digest(DECODER_SOURCE_MANIFEST),
        "projection_sha256": sha256(basis.astype("<f8").tobytes()).hexdigest(),
        "dev_episode_identity_global_sha256": sha256("".join(ids(dev)).encode()).hexdigest(),
        "dev_episode_identities": ids(dev),
        "selected_shared_update": selection, "dev_grid": objective, "dev_summary": panel_summary(dev),
        "decoder_and_feature_timing": timings, "fixtures": fixture_checks,
        "elapsed_seconds": perf_counter() - start, "runtime": runtime(),
        "held_generated": False,
    }
    outfile(ROOT / "receipts" / "development-selection.json", report)
    print(json.dumps({"selection": selection, "development_seconds": report["elapsed_seconds"],
                      "estimated_held_seconds": fixture_checks["estimated_held_seconds_with_slack"]}, sort_keys=True))


def runtime():
    return {"numpy": np.__version__, "torch": torch.__version__, "python": platform.python_version(),
            "torch_cpu_threads": torch.get_num_threads(), "device": "cpu"}


def assert_checkpoints():
    recorded = SETUP["checkpoint_sha256"]
    observed = {name: digest(MODELS / name / "4096.pt") for name in recorded}
    require(recorded == observed, "frozen checkpoint bytes changed")
    return observed


def interval(diff, rng, lower_is_better=True):
    seeds, n = diff.shape
    samples = []
    for start in range(0, SETUP["bootstrap_draws"], 256):
        count = min(256, SETUP["bootstrap_draws"] - start)
        s = rng.integers(seeds, size=(count, seeds))
        e = rng.integers(n, size=(count, n))
        samples.extend(diff[s[:, :, None], e[:, None, :]].mean(axis=(1, 2)))
    seed_means = diff.mean(axis=1)
    favorable = seed_means < 0 if lower_is_better else seed_means > 0
    return {
        "delta": float(diff.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "seed_deltas": seed_means.tolist(),
        "favorable_seeds": int(favorable.sum()),
    }


def test_cohort(panel, basis, selected, rng):
    start = perf_counter()
    branches, feature_receipt = pack_replay(panel, basis)
    true = panel.emissions()
    oracle_start = perf_counter()
    reference_p = exact_bayes(panel)
    measured = {"exact-Bayes": select_metrics(reference_p, true, panel)}
    measured["uniform"] = select_metrics(np.full_like(reference_p, 1 / N), true, panel)
    oracle_seconds = perf_counter() - oracle_start
    rate, decay = selected["rate"], selected["decay"]
    per_seed = {name: [] for name in METHODS}
    for item in branches:
        ka, df = item["K1"], item["T1"]
        preds = {
            "K1-route-online": online(ka["logits"], ka["route"], panel.states[:, 1:], rate, decay),
            "K1-dense-online": online(ka["logits"], ka["dense"], panel.states[:, 1:], rate, decay),
            "K1-frozen": softmax(ka["logits"].astype(np.float64)),
            "T1-dense-online": online(df["logits"], df["dense"], panel.states[:, 1:], rate, decay),
            "T1-frozen": softmax(df["logits"].astype(np.float64)),
        }
        require(all(np.array_equal(preds[x][:, 0], preds["K1-frozen"][:, 0])
                    for x in ("K1-route-online", "K1-dense-online")), "held matched initial probability differs")
        for name, values in preds.items():
            per_seed[name].append(select_metrics(values, true, panel))
    metrics = tuple(measured["exact-Bayes"])
    table = {key: {col: np.stack([v[col] for v in records]) for col in metrics}
             for key, records in per_seed.items()}
    for name, values in measured.items():
        table[name] = {col: np.broadcast_to(p, (len(SETUP["seed_pairs"]), len(p))) for col, p in values.items()}
    contrasts = {}
    pairs = (("K1-route-online", "K1-dense-online"), ("K1-route-online", "K1-frozen"),
             ("K1-dense-online", "K1-frozen"), ("T1-dense-online", "T1-frozen"),
             ("K1-route-online", "T1-dense-online"), ("K1-route-online", "exact-Bayes"),
             ("K1-dense-online", "exact-Bayes"))
    for a, b in pairs:
        contrasts[a + " minus " + b] = {
            key: interval(table[a][key] - table[b][key], rng, lower_is_better=not key.endswith("accuracy"))
            for key in metrics
        }
    return {
        "cohort": panel_summary(panel), "feature_receipt": feature_receipt,
        "means": {name: {col: float(x.mean()) for col, x in by.items()} for name, by in table.items()},
        "contrasts": contrasts, "bayes_and_uniform_seconds": oracle_seconds,
        "elapsed_seconds": perf_counter() - start,
    }


def gate(main):
    contrasts = main["contrasts"]
    early_metric = "early_post_switch_expected_nll"
    retention = "late_retained_expected_nll"

    def rule(key, seed_gate):
        early = contrasts[key][early_metric]
        last = contrasts[key][retention]
        return {
            "early_point_gain": early["delta"] <= -0.02,
            "early_paired_interval": early["ci95"][1] < 0.0,
            "early_seed_signs": early["favorable_seeds"] >= (2 if seed_gate else 0),
            "retained_noninferiority": last["ci95"][1] <= 0.01,
        }

    route = rule("K1-route-online minus K1-dense-online", True)
    baseline = rule("K1-route-online minus K1-frozen", False)
    return {"primary_feature_contrast": route, "frozen_reference_guard": baseline,
            "passed": all(route.values()) and all(baseline.values())}


def benchmark_held():
    start = perf_counter()
    path = ROOT / "receipts" / "development-selection.json"
    lock = load(path)
    for name, sha in lock["source_commitments_sha256"].items():
        require(digest(ROOT / name) == sha, "code or design changed after development selection")
    require(lock["held_generated"] is False, "development stage opened held cohorts")
    require(lock["runtime"] == runtime(), "held runtime differs from development")
    require(lock["original_decoder_source_sha256"] == architecture_pins(), "frozen decoder implementation changed")
    require(assert_checkpoints() == lock["frozen_checkpoint_sha256"], "frozen weights changed after developmental lock")
    basis = fixed_projection()
    require(sha256(basis.astype("<f8").tobytes()).hexdigest() == lock["projection_sha256"], "projection changed")
    seen = set(lock["dev_episode_identities"])
    seed_rng = np.random.default_rng(SETUP["paired_interval_seed"])
    out = {}
    for key in ("main", "noise", "late"):
        panel = episode(SETUP["cohorts"][key])
        held = ids(panel)
        require(not (seen & set(held)), "episode crossed development/held or held panel boundary")
        seen.update(held)
        out[key] = test_cohort(panel, basis, lock["selected_shared_update"], seed_rng)
        out[key]["episode_identity_sha256"] = sha256("".join(held).encode()).hexdigest()
    total = perf_counter() - start + lock["elapsed_seconds"]
    require(total <= SETUP["max_seconds"], "CPU evaluation exceeded the hard runtime cap")
    final = {
        "development_selection_sha256": digest(path),
        "frozen_weights_preserved": assert_checkpoints() == lock["frozen_checkpoint_sha256"],
        "held_episodes": out, "decision": gate(out["main"]),
        "shared_update": lock["selected_shared_update"], "runtime": runtime(),
        "total_dev_plus_held_wall_seconds": total,
    }
    outfile(ROOT / "receipts" / "held-outcome.json", final)
    print(json.dumps({
        "decision": final["decision"], "total_seconds": total,
        "held_episode_counts": {phase: panel["cohort"]["episodes"] for phase, panel in out.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fixture", "dev", "held"))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "fixture":
        print(json.dumps(fixture(fixed_projection()), sort_keys=True))
    elif args.stage == "dev":
        benchmark_dev()
    else:
        benchmark_held()
