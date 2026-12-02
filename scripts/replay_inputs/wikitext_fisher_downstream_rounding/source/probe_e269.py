"""Development-only exact replay and downstream precision attribution."""
from argparse import ArgumentParser
from collections import Counter
from gc import collect
from hashlib import sha256
from pathlib import Path
from time import monotonic
import os

import numpy as np
import torch

from custody_e249 import read_json, readiness, release_gate
from fisher_core import need
from precision_core import baseline_controls, derivative_controls
from probe_e257 import load
from probe_e262 import fixed_geometry, selected_snapshots
from rounding_e269 import CLEAN, CURVE, EVEN, FACTORIAL, NATIVE, ROUNDED, CENTRAL, factorial_panel, sgn, site_controls
from run_e249 import batch_move, hash_path, import_model, param_pin, peak, runtime, write

HERE = Path(__file__).resolve().parent
LOCK = HERE / "LOCK_E269.json"


def design(lock_pin=None):
    pin = lock_pin or hash_path(LOCK)
    lock = read_json(LOCK, pin)
    need(hash_path(HERE / "E262_STAGE.sha256") == lock["e262_stage_sha256"], "the inherited source manifest changed")
    inherited = read_json(HERE / "LOCK_E262.json", lock["e262_lock_sha256"])
    original = read_json(HERE / "LOCK_E257.json", inherited["e257_lock_sha256"])
    receipt = read_json(HERE / "inherited-e262-aggregate.json", lock["e262_aggregate_sha256"])
    need(receipt["study"] == inherited["study"] and receipt["status"] == "completed-development-only"
         and receipt["source_receipt_sha256"] == inherited["source_receipt_sha256"]
         and receipt["fit_release_sha256"] == inherited["fit_release_sha256"]
         and receipt["lock_sha256"] == lock["e262_lock_sha256"]
         and receipt["native_held_training_opened"] is False
         and receipt["per_article_logits_tangents_or_content_output"] is False and receipt["tf32_enabled"] is False
         and receipt["reference"] == "fp32_math_widened_BF16_QKV"
         and receipt["development_articles"] == inherited["rows"] == lock["development_rows"]
         and receipt["query_sites_per_article"] == len(original["scored_queries"]) == lock["query_sites"]
         and receipt["seeds"] == inherited["seeds"] == lock["seeds"] == original["seeds"]
         and receipt["arm"] == inherited["arm"] == "key-first" and receipt["age"] == inherited["age"] == 4883
         and original["subsample"] == 64 and inherited["layer"] == 0 and inherited["first_e257_batch"] == 0
         and lock["directions"] == inherited["directions"] and tuple(lock["factorial"]) == FACTORIAL
         and lock["radii"] == inherited["radii"] == [original["main_angle"], original["half_angle"]],
         "registered support, held exclusions or upstream precision commitments changed")
    rows = receipt["by_seed"]
    need([r["seed"] for r in rows] == lock["seeds"] and all(r["parameters_unchanged"] is True
         and r["exact_original_full_development_metric_replay"] is True for r in rows), "prior fused model roster changed")
    for cell in rows:
        for direction in lock["directions"]:
            acc = cell["diagnostic"]["directions"][direction]["accuracy"][CENTRAL]["by_lane"]
            need(acc[NATIVE]["within_tolerance"] is False and acc[ROUNDED]["within_tolerance"] is True
                 and acc[CLEAN]["within_tolerance"] is True, "inherited precision localization gate changed")
    return lock, inherited, original, receipt


def signed_decisions(records, lock):
    need([r["seed"] for r in records] == lock["seeds"], "seed decisions changed scope")
    output = {}
    for mode in FACTORIAL[1:]:
        per_seed, directional = {}, {}
        for row in records:
            per_direction = {}
            for direction in lock["directions"]:
                rr = row["diagnostic"]["directions"][direction]["radii"]
                need([r["theta"] for r in rr] == lock["radii"], "radius decision scope changed")
                recovery = [r["attribution"]["mode_recovery"][mode] for r in rr]
                signs = [r["shift_sign"] for r in recovery]
                stable_sign = signs[0] if len(set(signs)) == 1 else 0
                passed = stable_sign != 0 and all(r["explains_registered_central_gap"] for r in recovery)
                signed_nll = [sgn(r["lane_matched_covariance_metrics"][mode]["signed_nll_benefit"]
                                 - r["lane_matched_covariance_metrics"]["none"]["signed_nll_benefit"]) for r in rr]
                per_direction[direction] = {"stable_central_shift_sign": stable_sign, "both_radii_passed": passed,
                                            "signed_nll_benefit_shift_sign_by_radius": signed_nll,
                                            "signed_nll_benefit_shift_stable_nonzero": len(set(signed_nll)) == 1
                                            and signed_nll[0] != 0}
            per_seed[str(row["seed"])] = per_direction
        for direction in lock["directions"]:
            counts = Counter(v[direction]["stable_central_shift_sign"] for v in per_seed.values()
                             if v[direction]["both_radii_passed"])
            directional[direction] = {"passing_seeds_by_shift_sign": dict(counts),
                                      "at_least_two_same_signed_seeds_passed":
                                          max(counts.values(), default=0) >= lock["joint_minimum_seeds"]}
        joined = Counter(tuple(d[k]["stable_central_shift_sign"] for k in lock["directions"])
                         for d in per_seed.values() if all(x["both_radii_passed"] for x in d.values()))
        output[mode] = {"by_seed_and_direction": per_seed, "by_direction": directional,
                        "same_two_seeds_both_directions_stable_and_passed":
                            max(joined.values(), default=0) >= lock["joint_minimum_seeds"]}
    return output


def fixed_seed_means(records, lock):
    summary = {}
    for direction in lock["directions"]:
        directions = [r["diagnostic"]["directions"][direction] for r in records]
        n = len(directions)
        summary[direction] = {
            "direct_fp32_jvp_fisher_mean": sum(d["exact_fp32_jvp_fisher"] for d in directions) / n,
            "direct_fp32_jvp_nll_derivative_mean": sum(d["exact_fp32_jvp_nll_derivative"] for d in directions) / n,
            "radii": [],
        }
        for i, theta in enumerate(lock["radii"]):
            lanes = [d["radii"][i]["lane_matched_covariance_metrics"] for d in directions]
            summary[direction]["radii"].append({"theta": theta, "lane_means": {
                mode: {m: sum(row[mode][m] for row in lanes) / n
                       for m in (CENTRAL, EVEN, CURVE, "signed_nll_benefit")}
                for mode in (NATIVE, CLEAN, *FACTORIAL)
            }})
    return summary


def generated_probe(net, cfg, lock, original, inherited):
    raw = np.random.default_rng(lock["generated_seed"]).integers(0, 256,
                          size=(cfg["batch"], cfg["physical_row_bytes"]), dtype=np.uint8)
    x, y = batch_move(raw)
    pos, noise = fixed_geometry(x, cfg, original, inherited)
    _, _, _, base, _, _ = baseline_controls(net, x, pos)
    before = param_pin(net)
    hooks = site_controls(net, x, pos, base, base[1])
    derivative = derivative_controls(net, x, pos, noise, inherited)
    runs = []
    for _ in range(2):
        torch.cuda.synchronize()
        start = monotonic()
        values = factorial_panel(net, x, y, pos, noise, original, inherited, lock)
        torch.cuda.synchronize()
        runs.append((values, monotonic() - start))
    need(runs[0][0] == runs[1][0] and param_pin(net) == before, "generated aggregate repeats or state hashes changed")
    return {"actual_hook_controls": hooks, "native_flash_and_direct_jvp_controls": derivative,
            "two_generated_full_factorials_exact": True, "parameters_unchanged": True,
            "generated_panel_wall_seconds": [x[1] for x in runs]}


def main(a):
    start = monotonic()
    lock, inherited, original, receipt = design(a.e269_lock_sha256)
    need((a.source_sha256, a.generated_sha256, a.config_sha256, a.fit_release_sha256) == tuple(
         inherited[k] for k in ("source_receipt_sha256", "generated_receipt_sha256", "fit_config_sha256", "fit_release_sha256")),
         "E249 admission pins changed")
    cfg, _, source, pins = readiness(a)
    rt = runtime(cfg)
    torch.backends.cudnn.allow_tf32 = False
    need(rt == receipt["runtime"] and cfg["batch"] == lock["development_rows"] and cfg["seeds"] == lock["seeds"],
         "archived hardware runtime or fixed B16 shape changed")
    authority = release_gate(a.fit_release, a.fit_release_sha256, source, cfg, pins)
    roster = selected_snapshots(a.fit_root, authority, cfg, inherited)
    legacy = import_model(a.history, a.history_manifest, cfg)
    need(a.development_file.name == "development-windows.u8" and not a.development_file.is_symlink(),
         "only the exact named E249 development file enters the native grade")
    known = {r["seed"]: r for r in receipt["by_seed"]}
    need(all(known[r["seed"]]["checkpoint_sha256"] == age["checkpoint"]["sha256"] for r, age, _ in roster),
         "an E262 archived checkpoint changed before the generated gate")

    torch.cuda.reset_peak_memory_stats()
    model, load_seconds = load(legacy, cfg, *roster[0])
    limits = lock["resources"]
    try:
        generated = generated_probe(model, cfg, lock, original, inherited)
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        write(a.out / "generated-admission.json", {"study": lock["study"], "passed": False,
               "phase": "generated-rounding-and-forward-ad", "failure": type(exc).__name__, "reason": str(exc)[:450],
               "development_windows_opened": False})
        raise
    allocator = peak()
    del model
    collect()
    torch.cuda.empty_cache()
    projection = (monotonic() - start + limits["projection_headroom"] * len(roster)
                  * (2 * max(generated["generated_panel_wall_seconds"]) + load_seconds) + limits["closeout_seconds"])
    admitted = (projection <= limits["maximum_projection_seconds"] and max(allocator.values()) <= limits["max_allocator_bytes"])
    pre = write(a.out / "generated-admission.json", {
        "study": lock["study"], "passed": admitted, "projected_seconds": projection,
        "gpu_allocator": allocator, "checks": generated, "development_windows_opened": False,
    })
    need(admitted, "generated resource gate failed before development file access")

    raw = a.development_file.read_bytes()
    need(len(raw) == cfg["development_windows"] * cfg["physical_row_bytes"]
         and sha256(raw).hexdigest() == source["development_window_bytes_sha256"],
         "original development window identity changed")
    dev = np.frombuffer(raw, dtype=np.uint8).reshape(cfg["development_windows"], cfg["physical_row_bytes"])
    order = sorted(range(len(dev)), key=lambda i: sha256(f"{original['subset_salt']}:{i}".encode()).hexdigest())
    selected = dev[order[:original["subsample"]][:lock["development_rows"]]]
    x, y = batch_move(selected)
    pos, noise = fixed_geometry(x, cfg, original, inherited)
    rows = []
    for rec, age, snapshot in roster:
        need(monotonic() - start <= limits["application_seconds"], "application wall cap crossed")
        torch.cuda.reset_peak_memory_stats()
        model, _ = load(legacy, cfg, rec, age, snapshot)
        before = param_pin(model)
        seed = rec["seed"]
        diagnostic = factorial_panel(model, x, y, pos, noise, original, inherited, lock, known[seed]["diagnostic"])
        allocator = peak()
        need(before == param_pin(model) and max(allocator.values()) <= limits["max_allocator_bytes"],
             "checkpoint mutated or resource cap crossed")
        rows.append({"seed": seed, "checkpoint_sha256": age["checkpoint"]["sha256"], "gpu_allocator": allocator,
                     "parameters_unchanged": True, "diagnostic": diagnostic})
        del model
        collect()
        torch.cuda.empty_cache()
    elapsed = monotonic() - start
    need(elapsed <= limits["application_seconds"], "application wall cap crossed")
    result = {
        "study": lock["study"], "status": "completed-development-only", "lock_sha256": a.e269_lock_sha256,
        "e262_aggregate_sha256": lock["e262_aggregate_sha256"], "source_receipt_sha256": a.source_sha256,
        "fit_release_sha256": a.fit_release_sha256, "generated_admission_sha256": pre,
        "runtime": rt, "tf32_enabled": False, "elapsed_seconds": elapsed, "seeds": lock["seeds"],
        "development_articles": len(x), "query_sites_per_article": len(pos), "development_batches_scored": 1,
        "held_training_opened": False, "raw_content_logits_or_tangents_saved": False,
        "by_seed": rows, "central_recovery_decisions": signed_decisions(rows, lock),
        "fixed_seed_means": fixed_seed_means(rows, lock),
    }
    print("E269 aggregate", write(a.out / "aggregate.json", result), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for k in ("fit-release", "fit-root", "generated-receipt", "source-receipt", "history", "history-manifest", "development-file", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("e269-lock-sha256", "config-sha256", "source-sha256", "generated-sha256", "fit-release-sha256"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    a.out.mkdir(mode=0o700)
    try:
        main(a)
    except (RuntimeError, ValueError, KeyError, NotImplementedError, OSError) as error:
        write(a.out / "stop.json", {"study": "E269", "status": "stopped", "failure": type(error).__name__,
                                   "reason": str(error)[:500], "private_values_written": False})
        raise
