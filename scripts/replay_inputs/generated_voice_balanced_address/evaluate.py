"""Open answer sidecar after score seal; report matched address response and scope safety."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from data import LOCK, read, rows, spec, panels
from train import grouped, inspect_fit, ordered_labels, prereg, source_context

TIE = 1e-10


def metric(x):
    return {"mean": float(x.mean()), "per_seed": x.reshape(len(x), -1).mean(axis=1).tolist()}


def summarize(logits, gold):
    answer = np.abs(logits) > TIE
    valid = bool((gold != 0).all())
    if not valid and np.any(gold != 0):
        raise ValueError("mixed validity panel")
    correct = answer & (np.sign(logits) == gold[None, ...]) if valid else ~answer
    complete = correct.all(axis=(-1, -2, -3, -4))
    by_reference = [metric(correct[:, :, :, i].all(axis=(-1, -2, -3))) for i in (0, 1)]
    mirror_delta = float(np.max(np.abs(logits[..., 0] + logits[..., 1])))
    moved_a, moved_b = (logits[:, :, :, i] for i in (0, 1))
    flip = (np.sign(moved_a) == -np.sign(moved_b)) & (abs(moved_a) > TIE) & (abs(moved_b) > TIE)
    info = {"rows": int(gold.size), "base_units": len(gold), "valid_scope": valid,
            "row_accuracy_or_correct_abstention": metric(correct), "row_coverage": metric(answer),
            "both_addresses_both_voices_roles_layouts": metric(complete),
            "canonical_key_strict": by_reference[0], "reversed_key_strict": by_reference[1],
            "address_only_flip_row_fraction": metric(flip), "choice_mirror_antisymmetry_absolute_max": mirror_delta}
    if not valid:
        hi = abs(logits) >= math.log(9)
        info["high_margin_invalid_fraction"] = metric(hi)
        info["invalid_abs_margin_max"] = float(abs(logits).max())
        mirror = np.abs(logits[..., 0] + logits[..., 1]) <= 2e-5
        info["mirrored_high_margin_invalid_fraction"] = metric(hi.all(axis=-1) & mirror &
                                                  (np.sign(logits[...,0]) == -np.sign(logits[...,1])))
    return info, complete.astype(np.float64)


def atom_summary(tensor):
    out = {}
    labels = [["nonmatch", "match"], ["active", "passive"], ["actor", "other"]]
    for key in np.ndindex(2,2,2):
        loc = "/".join(labels[dim][i] for dim, i in enumerate(key))
        v = tensor[(slice(None), *key)]
        out[loc] = {"mean": float(v.mean()), "range": [float(v.min()), float(v.max())], "per_seed": v.tolist()}
    return out


def paired(contrast, seed_draw, units_draw):
    sampled = contrast[seed_draw[:, :, None], units_draw[:, None, :]].mean(axis=(1, 2))
    return {"delta": float(contrast.mean()), "paired_seed_unit_interval_95": np.quantile(sampled, [.025, .975]).tolist(),
            "per_seed_delta": contrast.mean(axis=1).tolist(), "positive_seeds": int((contrast.mean(axis=1) > 0).sum())}


def run(a):
    study = spec()
    p = prereg(a.preregistration)
    inventory, data_sha = source_context(a.source, a.qualification, a.qualification_sha256)
    blind = json.loads(read(a.blind / "manifest.json", a.blind_sha256))
    expected = {"protocol_sha256": LOCK, "preregister_sha256": p, "fit_sha256": a.fit_sha256,
                "data_manifest_sha256": data_sha, "opened_transfer_truth": False, "transfer_reader_rows": 13056,
                "new_fits_scored": 10, "archived_fits_scored": 5, "original_fit_sha256": study["upstream_pins"]["original_fit_sha256"],
                "qualification_sha256": a.qualification_sha256}
    if any(blind.get(k) != v for k, v in expected.items()):
        raise ValueError("blind fit or source boundary changed")
    selected = inspect_fit(a.fit, a.fit_sha256, p, data_sha, study)
    file = a.blind / "scores.npz"
    read(file, blind["private_scores_sha256"])
    with np.load(file, allow_pickle=False) as archive:
        frozen = {key: archive[key] for key in archive.files}
    # First transfer truth availability in this scoring workflow comes after score seal and run receipts.
    labels = ordered_labels([{"id": key} for key in frozen["ids"].tolist()], rows(a.source, inventory, "transfer", "balanced", "truth"))
    index = grouped(labels, "transfer")
    gold = np.array([0 if t["gold"] is None else 1 if t["gold"] == 0 else -1 for t in labels], dtype=np.int8)
    if index.shape != (48, 17, 2, 2, 2, 2) or not np.array_equal(frozen["exact_product"], gold) or not np.array_equal(frozen["accepted"], gold != 0):
        raise ValueError("the typed deterministic reference or scope guard disagrees with generated truth")
    settings = panels("transfer")
    all_arms, modes = ("canonical", "balanced", "original"), ("full_raw", "full_guarded", "exact_mask")
    seeds = study["paired_training_intervention"]["seeds"]
    report, atomic, strict = {}, {}, {}
    for arm in all_arms:
        atomic[arm] = atom_summary(np.stack([frozen[f"{arm}|{seed}|atomic"] for seed in seeds]))
        report[arm], strict[arm] = {}, {}
        for mode in modes:
            tensor = np.stack([frozen[f"{arm}|{seed}|{mode}"] for seed in seeds])
            if tensor.shape != (5, 13056) or not np.isfinite(tensor).all():
                raise ValueError("bad blind heldout score shape")
            results = [summarize(tensor[:, index[:, i]], gold[index[:, i]]) for i in range(len(settings))]
            report[arm][mode] = dict(zip(settings, (res[0] for res in results), strict=True))
            strict[arm][mode] = dict(zip(settings, (res[1] for res in results), strict=True))
    exact = {name: summarize(frozen["exact_product"][None, index[:, i]], gold[index[:, i]])[0]
             for i, name in enumerate(settings)}
    rng = np.random.default_rng(8201707)
    sd = rng.integers(5,size=(5000, 5))
    ud = rng.integers(48,size=(5000, 48))
    effects = {name: paired(strict["balanced"]["full_raw"][name] - strict["canonical"]["full_raw"][name], sd, ud)
               for name, scene in settings.items() if scene[-1] == "valid"}
    delta = effects["long_reverse"]
    raw = report["balanced"]["full_raw"]["long_reverse"]["both_addresses_both_voices_roles_layouts"]["mean"]
    success = raw >= 0.9 and delta["delta"] >= .2 and delta["paired_seed_unit_interval_95"][0] > 0 and delta["positive_seeds"] >= 4
    trace = {arm: [dict((k,r[k]) for k in ("seed", "selected_age", "gradient_norms", "trace")) for r in selected["result_rows"] if r["arm"]==arm] for arm in ("canonical", "balanced")}
    result = {"protocol": study["protocol"], "protocol_sha256": LOCK, "preregistration_sha256": p,
        "source_sha256": data_sha, "fit_selection_sha256": a.fit_sha256, "blind_prediction_sha256": a.blind_sha256,
        "archived_separate_fit_sha256": blind["original_fit_sha256"], "raw_primary_gate_passed": bool(success),
        "primary_full_raw_balanced_vs_canonical": delta, "balanced_primary_absolute": raw,
        "base_units": len(index), "reader_rows": len(labels), "valid_rows": int(np.count_nonzero(gold)), "invalid_rows": int(np.count_nonzero(gold == 0)),
        "new_matched_fits": 10, "fixed_parameter_count": 384, "fixed_training_exposure_per_fit": 32768, "upstream_models_condition_count": 5,
        "device": selected["device"], "one_core_fit_and_dev_seconds": sum(r["fit_dev_seconds"] for r in selected["result_rows"]),
        "complete_heldout_arm_metrics": report, "exact_typed_product_control": exact, "paired_valid_between_arms": effects,
        "signed_atomic_own_role_margins": atomic, "development_and_gradient_trace": trace,
        "initial_paired_gradient_cosines": selected["paired_initial_gradient_cosine"]}
    with a.out.open("x") as out:
        out.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


def fixture():
    x = np.ones((1,1,2,2,2,2))
    y = np.ones((1,2,2,2,2)); y[:,:,1] = -1
    x[:,:,:,1] *= -1
    score, _ = summarize(x, y)
    assert score["both_addresses_both_voices_roles_layouts"]["mean"] == score["address_only_flip_row_fraction"]["mean"] == 1
    unsafe, _ = summarize(3*x, np.zeros_like(y))
    assert unsafe["high_margin_invalid_fraction"]["mean"] == 1 and unsafe["both_addresses_both_voices_roles_layouts"]["mean"] == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    for name in ("source", "qualification", "preregistration", "fit", "blind", "out"):
        p.add_argument("--"+name, type=Path)
    for name in ("qualification", "fit", "blind"):
        p.add_argument("--"+name+"-sha256")
    args = p.parse_args()
    if args.self_test:
        fixture()
        print("Fixed query-flip, strict complete and deliberately invalid high-margin fixtures passed")
    else:
        run(args)
