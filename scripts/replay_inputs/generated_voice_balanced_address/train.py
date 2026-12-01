"""Matched CPU fit and model-blind stress predictions using pinned upstream feature code."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import LOCK, load_module, panels, read, rows, sha, spec, wire

ARMS = ("canonical", "balanced")
CELL = "silu_q_silu_k"
AGES = (0, 8, 16, 32, 64, 128, 256, 512)
GRAD_AGES = {0, 7, 15, 31}


def prereg(path):
    raw = path.read_bytes()
    verified = json.loads(raw)
    if verified["protocol_sha256"] != LOCK:
        raise ValueError("training preregistration protocol mismatch")
    for name, expected in verified["source_sha256"].items():
        read(Path(__file__).with_name(name), expected)
    return sha(raw)


def imports(pilot, stress, config):
    pins = config["upstream_pins"]
    original = load_module(pilot / "pilot.py", pins["original_pilot_code_sha256"], "original_voice_qk_head")
    sys.path.insert(0, str(stress.resolve()))
    features = load_module(stress / "score.py", pins["stress_feature_code_sha256"], "exact_pinned_extended_voice_features")
    original.prepare_cpu()
    return original, features


def source_context(path, qualification, qualification_sha):
    data = json.loads(read(qualification, qualification_sha))
    if data["protocol_sha256"] != LOCK or not data["all_matched_source_checks_passed"]:
        raise ValueError("earlier source qualification did not pass")
    inventory = json.loads(read(path / "manifest.json", data["data_manifest_sha256"]))
    return inventory, data["data_manifest_sha256"]


def ordered_labels(readers, gold):
    keyed = {row["id"]: row for row in gold}
    if {r["id"] for r in readers} != set(keyed):
        raise ValueError("source and answer lookup do not match")
    return [keyed[row["id"]] for row in readers]


def training_tensors(folder, inventory, phase, arm, features):
    readers = rows(folder, inventory, phase, arm, "reader")
    truth = ordered_labels(readers, rows(folder, inventory, phase, arm, "truth"))
    if any(t["gold"] not in (0, 1) for t in truth):
        raise ValueError("training is valid-key only")
    values, accepted, count = features.materialize(readers)
    if not np.all(accepted) or not np.all(count == 1):
        raise ValueError("training record pointer signature changed")
    labels = torch.tensor([float(t["gold"] == 0) for t in truth], dtype=torch.float32)
    # All admissible fit and dev contexts contain at most nine source records.
    return tuple(data[:, :9] for data in values[:3]), labels, truth


def grouped(labels, phase):
    units = sorted({t["unit"] for t in labels})
    unit_index = {key: i for i, key in enumerate(units)}
    selected_panels = {key: i for i, key in enumerate(panels(phase))}
    indices = np.full((len(units), len(selected_panels), 2, 2, 2, 2), -1, dtype=np.int64)
    for i, t in enumerate(labels):
        at = (unit_index[t["unit"]], selected_panels[t["panel"]], int(t["voice"] == "by_passive"), t["reference"], int(t["role"] == "other"), t["layout"])
        if indices[at] != -1:
            raise ValueError("duplicate voice/reference/role/slot tile")
        indices[at] = i
    if set(indices.ravel()) != set(range(len(labels))):
        raise ValueError("unpaired generated evaluation tile")
    return indices


@torch.no_grad()
def dev_check(model, x, gold, tile):
    logit = model(*x)
    if not torch.isfinite(logit).all():
        raise ArithmeticError("nonfinite fit checkpoint")
    good = ((logit > 0) == gold.bool()) & (logit.abs() > 1e-10)
    packed = good[tile]
    rates = [float(packed[:, :, :, i].flatten(2).all(dim=-1).double().mean()) for i in (0, 1)]
    strict = float(packed.flatten(2).all(dim=-1).double().mean())
    return strict, float(F.binary_cross_entropy_with_logits(logit, gold)), rates


def gradient(model):
    groups = {"q": [], "k": []}
    for name, param in model.named_parameters():
        groups[name[0]].append(param.grad.detach().flatten().numpy().copy())
    return {k: np.concatenate(v) for k, v in groups.items()}


def fit_arm(original, arm, seed, initial, schedule, tr, dev, tile, folder):
    train_x, train_gold, _ = tr
    dev_x, dev_gold, _ = dev
    model = original.Head(CELL)
    model.load_state_dict({key: torch.from_numpy(value) for key, value in initial.items()})
    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != 384:
        raise ValueError("parameter match changed")
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    traces, norms, initial_grad = [], [], None
    best = None
    t0 = time.monotonic()
    for age in range(513):
        if age in AGES:
            strict, loss, rates = dev_check(model, dev_x, dev_gold, tile)
            traces.append({"age": age, "development_both_addresses_full_tile": strict, "development_bce": loss,
                           "development_canonical_full_voice_role_layout": rates[0], "development_reversed_full_voice_role_layout": rates[1]})
            order = (-strict, loss, age)
            if best is None or order < best[0]:
                best = (order, original.state_numpy(model.state_dict()))
        if age == 512:
            break
        idx = schedule[age]
        opt.zero_grad(set_to_none=True)
        logit = model(*[x[idx] for x in train_x])
        bce = F.binary_cross_entropy_with_logits(logit, train_gold[idx])
        bce.backward()
        if age in GRAD_AGES:
            by_branch = gradient(model)
            norms.append({"before_step": age, "q_norm_l2": float(np.linalg.norm(by_branch["q"])),
                          "k_norm_l2": float(np.linalg.norm(by_branch["k"]))})
            if age == 0:
                initial_grad = by_branch
        opt.step()
    checkpoint = f"{arm}-{seed}.npz"
    dest = folder / checkpoint
    np.savez(dest, **best[1])
    stats = {"arm": arm, "seed": seed, "param_count": parameter_count, "steps": len(schedule), "exposure_count": schedule.numel(),
             "exposure_sha256": sha(schedule.numpy().astype("<i8",copy=False).tobytes()), "initial_sha256": original.state_digest(initial),
             "selected_age": best[0][2], "checkpoint": checkpoint, "checkpoint_sha256": sha(dest.read_bytes()),
             "trace": traces, "gradient_norms": norms, "fit_dev_seconds": time.monotonic() - t0}
    return stats, initial_grad


def fit(a):
    study = spec()
    pre = prereg(a.preregistration)
    original, features = imports(a.pilot, a.stress, study)
    inventory, dataset_sha = source_context(a.source, a.qualification, a.qualification_sha256)
    train = {arm: training_tensors(a.source, inventory, "train", arm, features) for arm in ARMS}
    dev = training_tensors(a.source, inventory, "development", "balanced", features)
    tile = torch.from_numpy(grouped(dev[2], "development"))
    if any(len(t[2]) != 3072 for t in train.values()) or len(dev[2]) != 1536:
        raise ValueError("development or exposure target drift")
    a.out.mkdir(mode=0o700)
    completed, initial_cosines = [], []
    for seed in study["paired_training_intervention"]["seeds"]:
        torch.manual_seed(seed)
        initial = original.state_numpy(original.Head(CELL).state_dict())
        schedule = original.exposure(seed, 3072, 512, 64)
        first = []
        for arm in ARMS:
            receipt, initial_grad = fit_arm(original, arm, seed, initial, schedule, train[arm], dev, tile, a.out)
            completed.append(receipt)
            first.append(initial_grad)
        deltas = {k: float(np.dot(first[0][k], first[1][k]) / (np.linalg.norm(first[0][k]) * np.linalg.norm(first[1][k])))
                  for k in ("q", "k")}
        initial_cosines.append({"seed": seed, "matched_initial_update_gradient_cosine": deltas})
    record = {"protocol_sha256": LOCK, "preregister_sha256": pre, "data_manifest_sha256": dataset_sha,
              "qualification_sha256": a.qualification_sha256, "opened_splits": ["train", "development"],
              "closed_transfer": True, "result_rows": completed, "paired_initial_gradient_cosine": initial_cosines,
              "device": "CPU", "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads()}
    raw = wire(record) + b"\n"
    (a.out / "manifest.json").write_bytes(raw)
    print("Training/development selection commitment SHA-256", sha(raw))


def inspect_fit(directory, commit, pre, data_sha, study):
    fit_manifest = json.loads(read(directory / "manifest.json", commit))
    expected = {"protocol_sha256": LOCK, "preregister_sha256": pre, "data_manifest_sha256": data_sha,
                "opened_splits": ["train", "development"], "closed_transfer": True, "threads": 1}
    if any(fit_manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("fit manifest does not hold the preregistered boundary")
    rows_ = fit_manifest["result_rows"]
    seeds = study["paired_training_intervention"]["seeds"]
    if len(rows_) != 10 or {(item["seed"], item["arm"]) for item in rows_} != {(seed, arm) for seed in seeds for arm in ARMS}:
        raise ValueError("paired fit not complete")
    for seed in seeds:
        matching = [x for x in rows_ if x["seed"] == seed]
        if len({(m["initial_sha256"], m["exposure_sha256"], m["steps"], m["exposure_count"], m["param_count"]) for m in matching}) != 1:
            raise ValueError("paired fit has different initialization or exposure")
    for row in rows_:
        ages = row["trace"]
        choose = min(ages, key=lambda m: (-m["development_both_addresses_full_tile"], m["development_bce"], m["age"]))
        if (row["selected_age"] != choose["age"] or [x["age"] for x in ages] != list(AGES)
                or (row["steps"], row["exposure_count"], row["param_count"]) != (512, 32768, 384)):
            raise ValueError("protected checkpoint selection changed")
        read(directory / row["checkpoint"], row["checkpoint_sha256"])
    return fit_manifest


@torch.no_grad()
def model_vectors(original, features, checkpoint, digest, tensors, accepted):
    read(checkpoint, digest)
    model = original.Head(CELL)
    with np.load(checkpoint, allow_pickle=False) as stored:
        model.load_state_dict({key: torch.from_numpy(stored[key]) for key in stored.files})
    parts = {"full_raw": [], "exact_mask": []}
    q, k, source, matched = tensors
    for offset in range(0, len(accepted), 512):
        cut = slice(offset, offset + 512)
        parts["full_raw"].append(model(q[cut], k[cut], source[cut]).numpy())
        parts["exact_mask"].append(model(q[cut], k[cut], matched[cut]).numpy())
    whole = {key: np.concatenate(values) for key, values in parts.items()}
    whole["exact_mask"] = np.where(accepted, whole["exact_mask"], 0)
    whole["full_guarded"] = np.where(accepted, whole["full_raw"], 0)
    xq, xk, xm, orientation = features.atomic_inputs()
    whole["atomic"] = (model(xq, xk, xm) * orientation).reshape(2, 2, 2).numpy()
    return whole


def predict(a):
    study = spec()
    pre = prereg(a.preregistration)
    original, features = imports(a.pilot, a.stress, study)
    inventory, dataset_sha = source_context(a.source, a.qualification, a.qualification_sha256)
    new = inspect_fit(a.fit, a.fit_sha256, pre, dataset_sha, study)
    prior_digest = study["upstream_pins"]["original_fit_sha256"]
    prior = original.inspect_fit(read(a.original_fit / "manifest.json", prior_digest), original.config(),
                                 original.study_prereg(a.pilot / "preregistration.json"), a.original_fit)
    old = [item for item in prior["fit_rows"] if (item["mode"], item["cell"]) == ("full", CELL)]
    rosters = [(item["arm"], item["seed"], a.fit / item["checkpoint"], item["checkpoint_sha256"]) for item in new["result_rows"]]
    rosters += [("original", item["seed"], a.original_fit / item["selected_checkpoint"], item["selected_checkpoint_sha256"]) for item in old]
    # Prediction opens the stress reader file only. Training truth and transfer truth are never needed here.
    readers = rows(a.source, inventory, "transfer", "balanced", "reader")
    tensors, accepted, count = features.materialize(readers)
    results = {"ids": np.asarray([r["id"] for r in readers], dtype="<U64"), "accepted": accepted, "keys": count,
               "exact_product": features.product_oracle(tensors, accepted)}
    for arm, seed, ck, ck_sha in rosters:
        for kind, array in model_vectors(original, features, ck, ck_sha, tensors, accepted).items():
            results[f"{arm}|{seed}|{kind}"] = array
    a.out.mkdir(mode=0o700)
    target = a.out / "scores.npz"
    np.savez(target, **results)
    ans = {"protocol_sha256": LOCK, "preregister_sha256": pre, "fit_sha256": a.fit_sha256,
           "original_fit_sha256": prior_digest, "qualification_sha256": a.qualification_sha256,
           "data_manifest_sha256": dataset_sha, "private_scores_sha256": sha(target.read_bytes()),
           "opened_transfer_truth": False, "new_fits_scored": 10, "archived_fits_scored": 5, "transfer_reader_rows": len(readers)}
    raw = wire(ans) + b"\n"
    (a.out / "manifest.json").write_bytes(raw)
    print("Balanced-address blind score commitment SHA-256", sha(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("fit", "predict"))
    for name in ("source", "qualification", "preregistration", "pilot", "stress", "out", "fit", "original_fit"):
        p.add_argument("--"+name.replace("_", "-"), type=Path)
    p.add_argument("--qualification-sha256")
    p.add_argument("--fit-sha256")
    a = p.parse_args()
    if not all((a.source, a.qualification, a.qualification_sha256, a.preregistration, a.pilot, a.stress, a.out)):
        p.error("source/qualification/run paths required")
    if a.phase == "fit":
        fit(a)
    else:
        if not (a.fit and a.fit_sha256 and a.original_fit):
            p.error("expected old and new fitted receipts")
        predict(a)
