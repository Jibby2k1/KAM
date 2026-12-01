"""Matched unit-level supervision dose screen with fresh dev/transfer geometry."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

LOCK = "1392895f7aac0dfc5cde06ef81f2e8f682cba703d1f1187ae056555b8973297b"
LABELS = ("zero", "one_eighth", "one_quarter", "one_half", "all")
AGES = (0, 8, 16, 32, 64, 128, 256, 512)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def read(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("fixed source or result SHA-256 mismatch")
    return data


def write(path, obj):
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    return sha(raw)


def protocol(path):
    spec = json.loads(read(Path(__file__).with_name("protocol.json"), LOCK))
    receipt = json.loads(path.read_bytes())
    if receipt["protocol_sha256"] != LOCK:
        raise ValueError("dose experiment moved its precommitment")
    read(Path(__file__), receipt["screen_code_sha256"])
    return spec, sha(path.read_bytes())


def previous(folder, cfg):
    for fn, key in (("data.py", "balanced_data_sha256"), ("train.py", "balanced_train_sha256"), ("evaluate.py", "balanced_evaluate_sha256")):
        read(folder / fn, cfg["previous"][key])
    sys.path.insert(0, str(folder.resolve()))
    found = tuple(importlib.import_module(name) for name in ("data", "train", "evaluate"))
    if any(Path(module.__file__).parent != folder.resolve() for module in found):
        raise ValueError("upstream module path mismatch")
    return found


def prepare(a, cfg, pre):
    d, _, _ = previous(a.balanced, cfg)
    prev = json.loads(read(a.balanced / "protocol.json", cfg["previous"]["balanced_protocol_sha256"]))
    d.validate_vocab(prev["splits"], cfg["new_source"])
    fresh = dict(prev, splits=cfg["new_source"])
    # Reuse the exact generator and independent geometry checker with only a new affixed source roster.
    with patch.object(d, "spec", lambda: fresh), patch.object(d, "LOCK", LOCK):
        d.build(a.grammar, a.source)
        qualification = d.qualify(a.grammar, a.source)
    qualification["replaces_no_train_rows"] = True
    qualification["dose_preregistration_sha256"] = pre
    qualification["no_earlier_scheme_reused_dev_or_test_vocabulary"] = True
    print("Dose source qualification SHA-256", write(a.qualification, qualification))


def qualified(a, pre):
    q = json.loads(read(a.qualification, a.qualification_sha256))
    if q["protocol_sha256"] != LOCK or q["dose_preregistration_sha256"] != pre or not q["all_matched_source_checks_passed"]:
        raise ValueError("fresh dose study has no verified source lock")
    inv = json.loads(read(a.source / "manifest.json", q["data_manifest_sha256"]))
    return inv, q


def train_source(a, cfg, training, features):
    orig_data = a.balanced / "private-source-v1"
    metadata, _ = training.source_context(orig_data, a.balanced / "qualification.json", cfg["previous"]["balanced_qualification_sha256"])
    read(orig_data / "manifest.json", cfg["previous"]["balanced_data_manifest_sha256"])
    canonical, alternate = (training.training_tensors(orig_data, metadata, "train", mode, features) for mode in ("canonical", "balanced"))
    can_x, can_y, can_rows = canonical
    alt_x, alt_y, alt_rows = alternate
    if len(can_rows) != 3072 or [x["id"] for x in can_rows] != [x["id"] for x in alt_rows]:
        raise ValueError("old source pair index drifted")
    changed = torch.tensor([r["reference"] == 1 for r in can_rows], dtype=torch.bool)
    if not torch.equal(can_y != alt_y, changed) or not torch.equal((can_x[0] != alt_x[0]).flatten(1).any(dim=1), changed):
        raise ValueError("row treatments extend beyond offered alternate key and label")
    if not torch.equal(can_x[1], alt_x[1]) or not torch.equal(can_x[2], alt_x[2]):
        raise ValueError("dense reader context or candidate-word features differ across treatments")
    unit_rows = defaultdict(list)
    for i, r in enumerate(can_rows):
        unit_rows[r["unit"]].append(i)
    units = sorted(unit_rows, key=lambda key: sha(wire((5821719, key))))
    if len(units) != 48 or {len(ix) for ix in unit_rows.values()} != {64}:
        raise ValueError("fixed dose granularity changed")
    mixes, filter_by_dose = {}, {}
    for name in LABELS:
        selected = set(units[:cfg["exposure"]["dose_context_units"][name]])
        select = torch.tensor([r["unit"] in selected for r in can_rows], dtype=torch.bool)
        blend = select & changed
        matrix = torch.where(blend[:, None, None], alt_x[0], can_x[0])
        mixes[name] = ((matrix, can_x[1], can_x[2]), torch.where(blend, alt_y, can_y), can_rows)
        filter_by_dose[name] = blend
    return units, unit_rows, mixes, filter_by_dose


def exposure(seed, order, unit_rows):
    rng = torch.Generator(device="cpu").manual_seed(seed * 1009 + 117)
    epochs = [torch.randperm(3072, generator=rng) for _ in range(10)]
    tail = []
    for start, stop, count in ((0, 6, 4), (6, 12, 4), (12, 24, 8), (24, 48, 16)):
        chosen = torch.randperm(stop - start, generator=rng)[:count].tolist()
        tail.extend(idx for j in chosen for idx in unit_rows[order[start + j]])
    if len(tail) != 2048 or len(set(tail)) != 2048:
        raise ArithmeticError("stratified tail ceased to match whole-unit exposures")
    final = torch.tensor(tail)[torch.randperm(len(tail), generator=rng)]
    return torch.cat([*epochs, final]).reshape(512, 64)


def fit(a, cfg, pre):
    _, train, _ = previous(a.balanced, cfg)
    from_data, q = qualified(a, pre)
    old_cfg = json.loads(read(a.balanced / "protocol.json", cfg["previous"]["balanced_protocol_sha256"]))
    orig, features = train.imports(a.pilot, a.stress, old_cfg)
    units, items, data, changed = train_source(a, cfg, train, features)
    dev = train.training_tensors(a.source, from_data, "development", "balanced", features)
    tile = torch.from_numpy(train.grouped(dev[2], "development"))
    a.out.mkdir(mode=0o700)
    fits = []
    for seed in cfg["exposure"]["five_fit_seeds"]:
        torch.manual_seed(seed)
        initial = orig.state_numpy(orig.Head(train.CELL).state_dict())
        schedule = exposure(seed, units, items)
        for dose in LABELS:
            expected = 32768 * cfg["exposure"]["dose_context_units"][dose] // 96
            changed_count = int(changed[dose][schedule].sum())
            if changed_count != expected:
                raise ArithmeticError("actual edited-question exposures missed the exact dose")
            receipt, _ = train.fit_arm(orig, dose, seed, initial, schedule, data[dose], dev, tile, a.out)
            receipt["changed_question_exposures"] = changed_count
            receipt["changed_distinct_rows"] = int(changed[dose].sum())
            fits.append(receipt)
        print("Finished all five exact paired dose fits for seed", seed, flush=True)
    source_hash = q["data_manifest_sha256"]
    record = {"protocol_sha256": LOCK, "preregistration_sha256": pre, "qualification_sha256": a.qualification_sha256,
              "fresh_source_manifest_sha256": source_hash, "unopened_transfer": True, "training_scope": ["prior generated train", "fresh generated development"],
              "rows": fits, "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads()}
    print("Dose fit SHA-256", write(a.out / "manifest.json", record))


def fit_checks(a, cfg, pre, q):
    roster = json.loads(read(a.fit / "manifest.json", a.fit_sha256))
    params = {"protocol_sha256": LOCK, "preregistration_sha256": pre, "unopened_transfer": True, "threads": 1,
              "qualification_sha256": a.qualification_sha256, "fresh_source_manifest_sha256": q["data_manifest_sha256"]}
    if any(roster.get(k) != v for k, v in params.items()):
        raise ValueError("dose fit boundary or source mismatch")
    lines = roster["rows"]
    if len(lines) != 25 or {(x["seed"], x["arm"]) for x in lines} != {(seed, dose) for seed in cfg["exposure"]["five_fit_seeds"] for dose in LABELS}:
        raise ValueError("incomplete matched dose/seed grid")
    for seed in cfg["exposure"]["five_fit_seeds"]:
        if len({(r["initial_sha256"], r["exposure_sha256"]) for r in lines if r["seed"] == seed}) != 1:
            raise ValueError("rows or starting bytes differ across a seed's dose arms")
    for item in lines:
        choose = min(item["trace"], key=lambda epoch: (-epoch["development_both_addresses_full_tile"], epoch["development_bce"], epoch["age"]))
        if (item["selected_age"] != choose["age"] or [r["age"] for r in item["trace"]] != list(AGES) or
            (item["param_count"], item["steps"], item["exposure_count"]) != (384, 512, 32768) or item["changed_question_exposures"] != 32768 * cfg["exposure"]["dose_context_units"][item["arm"]] // 96):
            raise ValueError("dev selection or changed dose exposure receipt drift")
        read(a.fit / item["checkpoint"], item["checkpoint_sha256"])
    return roster


def predict(a, cfg, pre):
    d, train, _ = previous(a.balanced, cfg)
    inv, q = qualified(a, pre)
    receipt = fit_checks(a, cfg, pre, q)
    old_cfg = json.loads(read(a.balanced / "protocol.json", cfg["previous"]["balanced_protocol_sha256"]))
    orig, features = train.imports(a.pilot, a.stress, old_cfg)
    records = d.rows(a.source, inv, "transfer", "balanced", "reader")
    f, ok, count = features.materialize(records)
    score_map = {"ids": np.asarray([r["id"] for r in records], dtype="<U64"), "valid": ok, "count": count,
                 "exact_typed_product": features.product_oracle(f, ok)}
    for item in receipt["rows"]:
        for key, value in train.model_vectors(orig, features, a.fit / item["checkpoint"], item["checkpoint_sha256"], f, ok).items():
            score_map[f"{item['arm']}|{item['seed']}|{key}"] = value
    a.out.mkdir(mode=0o700)
    archive = a.out / "scores.npz"
    np.savez(archive, **score_map)
    blind = {"protocol_sha256": LOCK, "preregistration_sha256": pre, "fit_sha256": a.fit_sha256,
             "source_manifest_sha256": q["data_manifest_sha256"], "source_rows": len(records), "raw_score_sha256": sha(archive.read_bytes()),
             "opened_transfer_truth": False}
    print("Dose blind prediction SHA-256", write(a.out / "manifest.json", blind))


def take_eval(a, cfg, pre):
    d, train, outcome = previous(a.balanced, cfg)
    inv, q = qualified(a, pre)
    fit_ = fit_checks(a, cfg, pre, q)
    seal = json.loads(read(a.blind / "manifest.json", a.blind_sha256))
    if (seal["protocol_sha256"] != LOCK or seal["fit_sha256"] != a.fit_sha256 or seal["preregistration_sha256"] != pre
            or seal["source_manifest_sha256"] != q["data_manifest_sha256"] or seal["opened_transfer_truth"] or seal["source_rows"] != 13056):
        raise ValueError("unaligned blind dose outputs")
    name = a.blind / "scores.npz"
    read(name, seal["raw_score_sha256"])
    with np.load(name, allow_pickle=False) as arrays:
        raw = {key: arrays[key] for key in arrays.files}
    labels = train.ordered_labels([{"id": id_} for id_ in raw["ids"].tolist()], d.rows(a.source, inv, "transfer", "balanced", "truth"))
    grouped = train.grouped(labels, "transfer")
    y = np.array([0 if r["gold"] is None else 1 if r["gold"]==0 else -1 for r in labels], dtype=np.int8)
    if not np.array_equal(y, raw["exact_typed_product"]) or not np.array_equal(y!=0, raw["valid"]):
        raise ValueError("scope guard or exact typed readback disagrees with independently locked truth")
    matrices, report, first = {}, {}, {}
    seeds = cfg["exposure"]["five_fit_seeds"]
    panel = list(d.panels("transfer"))
    short_names = set(d.panels("development"))
    valid = [name for name, vals in d.panels("transfer").items() if vals[-1] == "valid"]
    for dose in LABELS:
        matrices[dose], report[dose] = {}, {}
        for output in ("full_raw", "full_guarded", "exact_mask"):
            z = np.stack([raw[f"{dose}|{seed}|{output}"] for seed in seeds])
            if z.shape != (5,13056) or not np.isfinite(z).all():
                raise ValueError("partial or invalid blinded output")
            measure = [outcome.summarize(z[:, grouped[:, i]], y[grouped[:, i]]) for i in range(len(panel))]
            matrices[dose][output] = dict(zip(panel, (m[1] for m in measure), strict=True))
            report[dose][output] = dict(zip(panel, (m[0] for m in measure), strict=True))
        traces = [r for r in fit_["rows"] if r["arm"] == dose]
        attained = {r["seed"]: next((e["age"] for e in r["trace"] if e["development_both_addresses_full_tile"] >= .9), None) for r in traces}
        acute = list(attained.values())
        first[dose] = {"earliest_dev_grid_by_seed": attained, "earliest_all_five_achieve_90pct_dev_macro": max(acute) if None not in acute else None,
                       "selected_ages": {r["seed"]: r["selected_age"] for r in traces}, "changed_row_exposures": traces[0]["changed_question_exposures"],
                       "per_seed_development_and_gradient": [dict((k,r[k]) for k in ("seed","trace","gradient_norms")) for r in traces]}
    supported, long = [], []
    for dose, raw_panels in matrices.items():
        def meets(names):
            return all(np.all(raw_panels["full_raw"][name].mean(axis=1) >= .90) for name in names)
        if meets(short_names):
            supported.append(dose)
        if meets(valid):
            long.append(dose)
    rng = np.random.default_rng(9136671)
    sd, ud = rng.integers(5, size=(5000, 5)), rng.integers(48, size=(5000,48))
    delta = {}
    for dose in LABELS:
        delta[dose] = {}
        for name in valid:
            x = matrices[dose]["full_raw"][name] - matrices["zero"]["full_raw"][name]
            effect = outcome.paired(x, sd, ud)
            effect["paired_seed_effect_band"] = [min(effect["per_seed_delta"]), max(effect["per_seed_delta"])]
            delta[dose][name] = effect
    aggregate = {"protocol_sha256": LOCK, "preregister_sha256": pre, "source_manifest_sha256": q["data_manifest_sha256"], "fit_sha256": a.fit_sha256,
        "blind_sha256": a.blind_sha256, "minimum_tested_robust_dose_in_support": supported[0] if supported else None,
        "minimum_tested_robust_dose_including_long_and_position": long[0] if long else None,
        "all_robust_doses_in_support": supported, "all_robust_doses_including_long_and_position": long,
        "unit_early_learning": first, "fresh_transfer_rows": len(labels), "fresh_transfers_units": len(grouped),
        "invalid_transfer_rows": int(np.count_nonzero(y == 0)), "exact_product_accepted_valid_rows": int(np.count_nonzero(raw["valid"])),
        "verified_exact_product_correct_on_all_scopes": True, "fit_seconds_single_cpu_thread": sum(row["fit_dev_seconds"] for row in fit_["rows"]),
        "matched_raw_effects_by_panel": delta, "full_scope_metrics": report}
    print("Dose aggregate SHA-256", write(a.out, aggregate))


def fixture():
    units = [f"fixture-{i}" for i in range(48)]
    index = {key:list(range(i*64,(i+1)*64)) for i,key in enumerate(units)}
    exposure_mask = exposure(65, units, index)
    assert exposure_mask.shape == (512, 64) and torch.equal(exposure_mask, exposure(65, units, index))
    observations = torch.bincount(exposure_mask.reshape(-1), minlength=3072)
    assert observations.max() == 11 and observations.min() == 10
    for j in (0, 6, 12, 24, 48):
        assert int((exposure_mask < j*64).sum()) == 32768*j//48


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("fixture","prepare","fit","predict","evaluate"))
    for field in ("source","balanced","pilot","stress","grammar","preregistration","qualification","fit","blind","out"):
        p.add_argument("--"+field,type=Path)
    for field in ("qualification","fit","blind"):
        p.add_argument("--"+field+"-sha256")
    a = p.parse_args()
    if a.phase == "fixture":
        fixture()
        print("Exact nested-dose row exposure and reproducibility fixture passed")
    else:
        cfg, prereg = protocol(a.preregistration)
        {"prepare":prepare,"fit":fit,"predict":predict,"evaluate":take_eval}[a.phase](a,cfg,prereg)
