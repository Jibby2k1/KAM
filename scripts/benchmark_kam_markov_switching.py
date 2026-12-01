#!/usr/bin/env python3
"""Compare online counting and frozen neural reads when a Markov source changes."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from kam.data import markov_switching
from kam.data.markov_switching import count_predictive, draw, weighted_switch_predictive
from kam_learning_dynamics_markov import STATES, construct, hash_file
from kam_markov_phase_matched_curriculum import ARMS, MODES, SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-switching-markov-v1"
CONTEXTS = (64, 128, 192)
WINDOWS = (8, 16, 32, 64, 128)
DISCOUNTS = (.90, .95, .97, .99)
COHORTS = {
    "development": {"seed": 576031, "rows": 384, "alpha": .5, "bounds": (32, 96)},
    "test": {"seed": 576037, "rows": 768, "alpha": .5, "bounds": (32, 96)},
    "shifted": {"seed": 576041, "rows": 768, "alpha": .1, "bounds": (48, 144)},
}
FIT_SWITCHES = tuple(range(32, 97))
FITTED_AGE = 4096
RETENTION = .25
CLASSICAL = ("stationary", "window", "discounted", "online-mixture", "supplied-boundary")
NEURAL = ("native", "last-phase-128")


def cohort(split):
    spec = COHORTS[split]
    start, final = spec["bounds"]
    return draw(spec["seed"], spec["rows"], max(CONTEXTS), STATES, spec["alpha"], tuple(range(start, final + 1)), RETENTION)


def prefix(data):
    return data.symbols[:, :-1]


def evaluate(data, probabilities):
    true = data.active_probabilities()
    assert true.shape == probabilities.shape and np.allclose(probabilities.sum(axis=-1), 1.)
    model = np.log(probabilities.clip(min=1e-300))
    full_ce = -(true * model).sum(axis=-1)
    sampled_ce = -np.take_along_axis(model, data.symbols[:, 1:, None], axis=-1).squeeze(-1)
    return full_ce, sampled_ce


def freeze(work, parent):
    ref = parent / "ld-curriculum-manifest.json"
    lock = read(ref)
    reserved = set(sum(lock["cohorts"].values(), []))
    inputs, pins = {}, {}
    for split in COHORTS:
        data = cohort(split)
        identities = data.identities()
        assert len(set(identities)) == COHORTS[split]["rows"] and not reserved.intersection(identities)
        reserved.update(identities)
        inputs[split] = {"episode_sha256": identities, "symbols_sha256": sha256(data.symbols.astype("<i8").tobytes()).hexdigest()}
    for seed in SEEDS:
        path = parent / f"ld-curriculum-{seed}.json"
        given = read(path)
        assert given["manifest_sha256"] == hash_file(ref)
        pins[str(seed)] = {"receipt_sha256": hash_file(path), "checkpoints": {
            k: v["trace"][str(FITTED_AGE)]["snapshot_sha256"] for k, v in given["outcomes"].items()}}
    data = cohort("development")
    observed = prefix(data)
    rates = {}
    for name, candidates, kw in (("window", WINDOWS, "window"), ("discount", DISCOUNTS, "discount")):
        risks = []
        for value in candidates:
            pred = count_predictive(observed, STATES, .5, **{kw: value})
            ce, _ = evaluate(data, pred)
            risks.append((float(ce[:, 96:128].mean()), value))
        rates[name] = {"choices": risks, "selected": min(risks)[1]}
    write_json(work / "ld-switching-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": hash_file(Path(__file__)),
        "generator_sha256": hash_file(Path(markov_switching.__file__)), "parent_sha256": hash_file(ref),
        "cohorts": COHORTS, "locked_inputs": inputs, "seed_checkpoint_pins": pins,
        "context_endpoints": CONTEXTS, "switch_prior": {"times": FIT_SWITCHES, "no_switch": RETENTION},
        "selection": rates, "minimum_expected_nll_gain": .02, "retention_loss_cap": .03,
    })


def registered(work):
    path = work / "ld-switching-manifest.json"
    s = read(path)
    assert s["protocol"] == PROTOCOL and s["source_sha256"] == hash_file(Path(__file__))
    assert s["generator_sha256"] == hash_file(Path(markov_switching.__file__))
    return path, s


def material(name, lock):
    data = cohort(name)
    p = lock["locked_inputs"][name]
    assert data.identities() == tuple(p["episode_sha256"])
    assert sha256(data.symbols.astype("<i8").tobytes()).hexdigest() == p["symbols_sha256"]
    return data


def classical_run(work):
    f, s = registered(work)
    results = {}
    for split in ("test", "shifted"):
        data = material(split, s)
        x = prefix(data)
        fitted = s["selection"]
        results[split] = {}
        for mode in CLASSICAL:
            before = perf_counter()
            if mode == "online-mixture":
                probs, change_prob = weighted_switch_predictive(x, STATES, .5, FIT_SWITCHES, RETENTION)
                change_labels = (data.switch_step[:, None] >= 0) & (np.arange(x.shape[1]) >= data.switch_step[:, None])
                calibration = {
                    "brier": float(np.mean(np.square(change_prob - change_labels))),
                    "pre_switch_false_positives": float(np.mean(change_prob[~change_labels] >= .5)),
                    "post_switch_detection_fraction": float(np.mean(change_prob[change_labels] >= .5)),
                }
            else:
                args = {
                    "stationary": {}, "window": {"window": fitted["window"]["selected"]},
                    "discounted": {"discount": fitted["discount"]["selected"]},
                    "supplied-boundary": {"known_switch": data.switch_step},
                }[mode]
                probs = count_predictive(x, STATES, .5, **args)
                calibration = None
            cost = perf_counter() - before
            exact, one = evaluate(data, probs)
            slices = []
            for i, switch in enumerate(data.switch_step):
                slices.append(None if switch < 0 else float(exact[i, switch + 1:switch + 17].mean()))
            results[split][mode] = {
                "overall_expected_nll": exact[:, 96:128].mean(axis=1).tolist(),
                "overall_sample_nll": one[:, 96:128].mean(axis=1).tolist(),
                "near_switch_expected_nll": slices,
                "sustained_index": np.flatnonzero(data.switch_step < 0).tolist(),
                "endpoints_expected_nll": {str(w): exact[:, w - 1].tolist() for w in CONTEXTS},
                "endpoints_sample_nll": {str(w): one[:, w - 1].tolist() for w in CONTEXTS},
                "has_change_calibration": calibration, "array_seconds": cost,
            }
    write_json(work / "ld-switching-classical.json", {"protocol": PROTOCOL, "manifest_sha256": hash_file(f), "results": results})


def neural_run(work, parent, seed):
    import torch

    from audit_kam_markov_recency import scores
    from kam.transformer.positional_controls import TranslatedSinusoid

    f, s = registered(work)
    target = s["seed_checkpoint_pins"][str(seed)]
    assert hash_file(parent / f"ld-curriculum-{seed}.json") == target["receipt_sha256"]
    assert hash_file(parent / "ld-curriculum-manifest.json") == s["parent_sha256"]
    datasets = {split: material(split, s) for split in ("test", "shifted")}
    results = {}
    with torch.inference_mode():
        for arm, mode in product(ARMS, MODES):
            label = f"{arm}-{mode}"
            model = construct(seed, arm, torch.device("cuda"))
            model.position = TranslatedSinusoid(model.config.d_model, minimum=-256, maximum=1024).cuda()
            model.eval()
            ckpt = parent / "snapshots" / f"{seed}-{label}" / f"{FITTED_AGE}.pt"
            assert hash_file(ckpt) == target["checkpoints"][label]
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["model"])
            results[label] = {}
            for split, data in datasets.items():
                combined = {}
                for endpoint, positions in product(CONTEXTS, NEURAL):
                    model.position.offset = 0 if positions == "native" else 128 - (endpoint - 1)
                    torch.cuda.synchronize()
                    tick = perf_counter()
                    logp = scores(model, data.symbols[:, :endpoint])
                    torch.cuda.synchronize()
                    seconds = perf_counter() - tick
                    true = data.active_probabilities()[:, endpoint - 1]
                    expected_loss = -(true * logp).sum(axis=1)
                    sample_loss = -logp[np.arange(len(data.symbols)), data.symbols[:, endpoint]]
                    combined.setdefault(positions, {})[str(endpoint)] = {
                        "expected_nll": expected_loss.tolist(), "sample_nll": sample_loss.tolist(), "seconds": seconds}
                results[label][split] = combined
    write_json(work / f"ld-switching-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": hash_file(f),
               "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "seed": seed, "results": results})


def summarize(work, output):
    f, s = registered(work)
    signatures = {f.stem: hash_file(f)}
    raw = work / "ld-switching-classical.json"
    q = read(raw)
    assert q["protocol"] == PROTOCOL and q["manifest_sha256"] == hash_file(f)
    signatures[raw.stem] = hash_file(raw)
    values = {}
    for seed in SEEDS:
        raw = work / f"ld-switching-{seed}.json"
        z = read(raw)
        assert z["protocol"] == PROTOCOL and z["manifest_sha256"] == hash_file(f) and z["seed"] == seed
        values[seed] = z["results"]
        signatures[raw.stem] = hash_file(raw)
    rng = np.random.default_rng(576269)
    table = {}
    for name, split in q["results"].items():
        dimensions = len(split["stationary"]["overall_expected_nll"])
        panels = {"overall": np.arange(dimensions), "retained": np.array(split["stationary"]["sustained_index"]),
                  "near_switch": np.array([i for i, val in enumerate(split["stationary"]["near_switch_expected_nll"]) if val is not None])}
        draws = {k: rng.integers(len(ix), size=(10000, len(ix))) for k, ix in panels.items()}

        def summary(items, panel):
            items = np.asarray(items, dtype=np.float64)
            assert np.isfinite(items).all()
            lo, hi = np.quantile(items[draws[panel]].mean(axis=1), (.025, .975))
            return {"mean": float(items.mean()), "paired95": [float(lo), float(hi)]}

        classical = {}
        for m, cell in split.items():
            current = {}
            for panel, indexes in panels.items():
                metric = "near_switch_expected_nll" if panel == "near_switch" else "overall_expected_nll"
                data = np.asarray(cell[metric], dtype=np.float64)[indexes]
                control = np.asarray(split["stationary"][metric], dtype=np.float64)[indexes]
                current[panel] = {"expected_nll": summary(data, panel),
                                  "delta_from_stationary": summary(data - control, panel)}
            current["overall_sample_nll"] = summary(cell["overall_sample_nll"], "overall")
            current["phase_endpoints"] = {k: summary(v, "overall") for k, v in cell["endpoints_expected_nll"].items()}
            current["array_seconds"] = cell["array_seconds"]
            current["calibration"] = cell["has_change_calibration"]
            classical[m] = current
        neural = {}
        for arm, mode, pos, endpoint in product(ARMS, MODES, NEURAL, map(str, CONTEXTS)):
            label = f"{arm}-{mode}"
            vector = np.asarray([v[label][name][pos][endpoint]["expected_nll"] for v in values.values()])
            reference = np.asarray(split["online-mixture"]["endpoints_expected_nll"][endpoint])
            naive = np.asarray([v[label][name]["native"][endpoint]["expected_nll"] for v in values.values()])
            result = {"expected_nll": summary(vector.mean(axis=0), "overall"),
                      "seed_expected_nll": vector.mean(axis=1).tolist(),
                      "delta_from_mixture": summary(vector.mean(axis=0) - reference, "overall"),
                      "delta_from_native": summary((vector - naive).mean(axis=0), "overall")}
            neural.setdefault(label, {}).setdefault(pos, {})[endpoint] = result
        table[name] = {"cases": {k: len(ix) for k, ix in panels.items()}, "classical": classical, "neural": neural}
    baseline = table["test"]["classical"]["online-mixture"]
    gain = baseline["overall"]["delta_from_stationary"]
    retention = baseline["retained"]["delta_from_stationary"]
    gate = gain["mean"] <= -.02 and gain["paired95"][1] < 0. and retention["paired95"][1] <= .03
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": signatures, "primary_gate": gate,
                        "selection": s["selection"], "results": table})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "classical", "neural", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("target", type=Path, nargs="?")
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.target)
    elif a.phase == "classical":
        classical_run(a.work)
    elif a.phase == "neural":
        neural_run(a.work, a.target, a.seed)
    else:
        summarize(a.work, a.target)
