"""Custodian-only grade of the exact E248 hashed one-view and mirror policies."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analyze_e209 import authenticate, means, measures, paired, point, source_gold
from common import HERE, HEX, checked, digest, key, require, write
from control_e248 import design_e248
from grade import SEEDS, UNT
from layout_e236 import original_work
from layout_e248 import audit_regroup, audit_serving, regroup, selected_view, serving_census, serving_units
from release_e209 import gate, pins
from score_e209 import authenticate_wire
from verify_e248 import verify_record


def design_e255():
    cfg, e209, models, e236, source, e248, shapes, census, peers = design_e248()
    lock = json.loads((HERE / "SCORE_LOCK_E255.json").read_bytes())
    require(digest(HERE / "E248_STAGE.sha256") == lock["e248_stage_sha256"]
            and digest(HERE / "SCORE_LOCK_E248.json") == lock["e248_lock_sha256"],
            "changed E248 stage or prospective lock")
    decision = checked(HERE / "inherited-held-decision.json", lock["upstream_held_decision_sha256"])
    qualification = checked(HERE / "inherited-e209-source-qualification.json", lock["source_qualification_sha256"])
    role = qualification["source_role_counts"]["held"]
    private_pins = qualification["private_commitments"]["held"]
    require(qualification["status"] == "qualified" and qualification["study"] == e209["source_study"]
            and qualification["exact_candidate_source_roles_disjoint"] is True
            and role["admitted_components"] == source["rows"] == lock["held_groups"]
            and private_pins["blind_source_sha256"] == source["qualified_blind_source_sha256"]
            and private_pins["gold_attribution_sha256"] == source["qualified_scorer_sha256"]
            and lock["source_qualification_sha256"] == e209["source_qualification_sha256"],
            "the 384 normalized-title source groups or qualified role commitments changed")
    require(decision["study"] == e209["study"] and decision["role"] == "held"
            and decision["aggregate_only"] is True and decision["inference_consumed_no_labels"] is True
            and decision["gold_access_after_score_and_offset_seals"] is True
            and decision["optimization_or_picker_using_held"] is False
            and decision["rows"] == source["rows"] and decision["frozen_protocol_pins"] == pins()
            and decision["source_receipt_sha256"] == e236["base_role_source_sha256"]
            and decision["score_seal_sha256"] == e236["historical_e209_score_sha256"]
            and decision["calibration_decision_sha256"] == lock["calibration_decision_sha256"] == source["calibration_decision_sha256"]
            and decision["offsets_sha256"] == lock["offset_sha256"] == source["offsets_sha256"]
            and decision["equivalence_tolerance"] == lock["equivalence_edge"] == e209["practical_equality_margin"]
            and decision["bootstrap"] == lock["paired_bootstrap"] == e209["bootstrap"]
            and tuple(decision["seed_order"]) == tuple(SEEDS), "inherited E209 held aggregate provenance changed")
    roster = tuple(key(cfg["checkpoints"][i]) for i in e236["checkpoint_indices"])
    require(roster == (UNT, "731201-lower_lr_kl05-kam", "731201-lower_lr_kl05-dot"),
            "fixed checkpoint set changed")
    return cfg, e209, models, e236, source, e248, shapes, census, peers, lock, decision, roster


def e248_gate(terminals, summary_path, summary_pin, design):
    cfg, _, models, e236, _, e248, shapes, census, peers, lock, _, roster = design
    require(len(terminals) == len(roster) and len({s for _, s in terminals}) == len(roster)
            and len({str(p) for p, _ in terminals}) == len(roster)
            and all(HEX.fullmatch(pin) for _, pin in terminals) and HEX.fullmatch(summary_pin),
            "all three distinct E248 terminal pins and the CPU aggregate pin are required")
    receipts = {}
    for name, pin in terminals:
        tag, cell = verify_record(Path(name), pin, cfg, models, e236, e248, shapes, census, peers)
        require(tag not in receipts and cell["status"] == "sealed-complete",
                "a frozen E248 checkpoint lacked complete peer, schedule or timed fidelity")
        receipts[tag] = cell
    require(set(receipts) == set(roster), "incomplete fixed E248 checkpoint roster")
    output = checked(summary_path, summary_pin)
    practical = all(r["data"]["timing"]["practical_saturated_throughput_passed"] for r in receipts.values())
    expected = {"study": e248["study"], "aggregate_only": True, "checkpoint_order": list(roster),
                "all_three_exact_serving_timing_complete": True,
                "all_three_practical_saturated_throughput_passed": practical,
                "semantic_qualification": "pending separate grade", "singleton_latency_measured": False,
                "checkpoints": receipts}
    require(output == expected, "independent E248 CPU aggregate did not match replayed terminals exactly")
    require(practical or not lock["require_e248_practical_throughput_to_release"],
            "the E248 practical sustained-throughput gate did not authorize grade")
    return receipts


def reconstruct_assignment(grouped, source, e236, e248, shapes, census, peers):
    tasks, _ = original_work(grouped, source["rows"], e236["original_batch"])
    require(len(audit_regroup(tasks, regroup(tasks), shapes)) == peers,
            "E248 peer census does not replay on the authenticated blind wire")
    units = serving_units(tasks, source["rows"], e248["one_view_salt"])
    audit_serving(tasks, units, source["rows"], e248["one_view_salt"])
    require(serving_census(units) == census, "E248 serving schedule does not replay on the authenticated blind wire")
    mapping = {case: view for unit in units for case, view in unit.selected}
    orders = np.asarray([mapping[i] for i in range(source["rows"])], dtype=np.int64)
    direct = [
        int(sha256((e248["one_view_salt"] + "/" + str(i)).encode("ascii")).hexdigest()[:2], 16) % 2
        for i in range(source["rows"])
    ]
    require(orders.tolist() == direct == [selected_view(i, e248["one_view_salt"]) for i in range(source["rows"])],
            "opaque assignment disagrees with the independently evaluated E248 hash")
    return orders


def sealed_margins(margins, offset, selected):
    require(margins.shape == (len(selected), 2) and np.isfinite(margins).all()
            and np.isfinite(offset) and np.isin(selected, (0, 1)).all(), "invalid blind policy scores")
    i = np.arange(len(selected))
    chosen = margins[i, selected]
    opposite = margins[i, 1 - selected]
    sign = 1 - 2 * selected
    pooled = (margins[:, 0] - margins[:, 1]) / 2
    require(np.array_equal(sign * ((chosen - opposite) / 2), pooled),
            "mirrored E248 assigned-order readout disagrees with the canonical E209 pool")
    return {"hashed_one_view_raw_as_timed": sign * chosen, "hashed_one_view_corrected": sign * (chosen - offset),
            "mirrored_pool": pooled}


def replay_original(held, offsets, truth, assigned, nearest, e209, decision):
    measured = {tag: measures(z, offsets[tag], truth, assigned) for tag, z in held.items()}
    matched, original_one = paired(measured, e209)
    by_tag = {tag: point(r) for tag, r in measured.items()}

    def merge(mode):
        rows = [measured[f"{seed}-lower_lr_kl05-{mode}"] for seed in SEEDS]
        return point({k: np.concatenate([d[k] for d in rows]) for k in rows[0]})

    rebuilt = {
        "checkpoint_summary": by_tag,
        "arm_summary": {"untouched": by_tag[UNT], "kam": merge("kam"), "dot": merge("dot")},
        "matched_raw_order_confirmation": matched, "prospective_one_pass_calibration": original_one,
        "nearest_reference": float(nearest.mean()),
    }
    require(all(decision[k] == v for k, v in rebuilt.items()),
            "inherited E209 original full grade did not replay exactly")


def stats(vector, draws):
    vector = np.asarray(vector, dtype=float)
    means = vector[draws].mean(axis=1)
    return {"point": float(vector.mean()), "paired_conditional_90": np.quantile(means, [.05, .95]).tolist(),
            "paired_conditional_95": np.quantile(means, [.025, .975]).tolist()}


def effects(scores, truth, draws, lock):
    pool = scores["mirrored_pool"]
    y_pool = truth * pool
    pool_hits = y_pool > 0
    pool_tie = pool == 0
    pool_nll = np.logaddexp(0., -y_pool)
    quality = {}
    for mode in ("hashed_one_view_corrected", "hashed_one_view_raw_as_timed"):
        row = scores[mode]
        signed = truth * row
        hits = signed > 0
        tie = row == 0
        nll = np.logaddexp(0., -signed)
        delta = stats(hits.astype(int) - pool_hits, draws)
        lo, hi = delta["paired_conditional_90"]
        different_sign = np.sign(row) != np.sign(pool)
        owner_free = np.maximum(
            abs(np.logaddexp(0., row) - np.logaddexp(0., pool)),
            abs(np.logaddexp(0., -row) - np.logaddexp(0., -pool)),
        )
        quality[mode] = {
            "one_view_correct": int(hits.sum()), "mirror_correct": int(pool_hits.sum()),
            "one_view_accuracy": float(hits.mean()), "mirror_accuracy": float(pool_hits.mean()),
            "paired_accuracy_one_view_minus_mirror": delta,
            "paired_binary_nll_one_view_minus_mirror": stats(nll - pool_nll, draws),
            "one_view_binary_nll": float(nll.mean()), "mirror_binary_nll": float(pool_nll.mean()),
            "either_candidate_hypothetical_nll_shift": {
                "mean_worst_case_absolute": float(owner_free.mean()), "max_worst_case_absolute": float(owner_free.max())},
            "choice_or_tie_disagreement_count": int(different_sign.sum()),
            "correctness_disagreement_count": int((hits != pool_hits).sum()),
            "tie_effects": {
                "one_view_ties": int(tie.sum()), "mirror_ties": int(pool_tie.sum()),
                "both_tied": int((tie & pool_tie).sum()), "one_view_only_tied": int((tie & ~pool_tie).sum()),
                "mirror_only_tied": int((pool_tie & ~tie).sum()),
                "mirror_correct_one_view_tied": int((pool_hits & tie).sum()),
                "one_view_correct_mirror_tied": int((hits & pool_tie).sum()),
                "both_nontied_disagree": int((different_sign & ~tie & ~pool_tie).sum()),
            },
        }
        if mode == "hashed_one_view_corrected":
            quality[mode]["paired_accuracy_equivalence_passed"] = -lock["equivalence_edge"] < lo <= hi < lock["equivalence_edge"]
    return quality


def original_roles(e209_root, e236, lock, calibration_run=None):
    offsets = e209_root / "offset-fit-after-calibration-seal-v1" / "offsets.json"
    dev = e209_root / "calibration-grade-after-offset-seal-v1" / "decision.json"
    cal_pin = lock["calibration_provenance"]
    release = {"offset_file": offsets, "offset_pin": lock["offset_sha256"],
               "dev_decision": dev, "dev_pin": lock["calibration_decision_sha256"]}
    cal = SimpleNamespace(role="calibration",
                          run=calibration_run or e209_root / "result-calibration" / "calibration-53749040",
                          source=e209_root / "calibration-input" / "role-source-receipt.json",
                          source_pin=cal_pin["source_sha256"], terminal_pin=cal_pin["terminal_sha256"],
                          seal=cal_pin["score_sha256"])
    held = SimpleNamespace(role="held", run=e209_root / "result-held" / "held-53750769",
                           source=e209_root / "held-input" / "role-source-receipt.json",
                           source_pin=e236["base_role_source_sha256"], terminal_pin=e236["historical_e209_terminal_sha256"],
                           seal=e236["historical_e209_score_sha256"], **release)
    return cal, held, release


def pre_role(a, design):
    cfg, e209, models, e236, source, e248, shapes, census, peers, lock, _, roster = design
    receipts = e248_gate(a.terminal, Path(a.e248_summary[0]), a.e248_summary[1], design)
    cal, held, release = original_roles(a.e209, e236, lock, a.calibration_run)
    reconstructed, cal_data = authenticate(cal, cfg, e209, models)
    offset_record, _ = gate(release["offset_file"], release["offset_pin"], release["dev_decision"], release["dev_pin"], e209)
    offsets = offset_record["offsets"]
    require(offset_record["calibration_score_seal_sha256"] == cal.seal
            and offset_record["calibration_source_receipt_sha256"] == cal.source_pin
            and offset_record["calibration_blind_roster_sha256"] == reconstructed["blind_roster_sha256"]
            and means(cal_data) == offsets, "frozen label-free E209 fit did not replay exactly")
    source_observed, held_data = authenticate(held, cfg, e209, models)
    require(source_observed == source, "E209 held source receipt differs from E248")
    hist = checked(held.run / "score-seal.json", held.seal)
    require(all(receipts[t]["data"]["historical_checkpoint_score_sha256"] == hist["scores"][t] for t in roster),
            "E248 did not compare against the exact E209 held raw commitments")
    blind = authenticate_wire(a.e209 / "held-input" / "reader-private" / "wire.json", source, cfg, e209)
    selected = reconstruct_assignment(blind, source, e236, e248, shapes, census, peers)
    policy = {tag: sealed_margins(held_data[tag], offsets[tag], selected) for tag in roster}
    timing = {tag: receipts[tag]["data"]["timing"] for tag in roster}
    index = {tag: {k: receipts[tag][k] for k in ("terminal_sha256", "aggregate_sha256")} for tag in roster}
    gate_pin = write(a.output / "pre-role-admission.json", {
        "study": lock["study"], "held_roles_read": False,
        "e248_cpu_summary_sha256": a.e248_summary[1], "e248_terminal_index": index,
        "e248_lock_sha256": lock["e248_lock_sha256"], "e209_source_receipt_sha256": held.source_pin,
        "e209_held_score_sha256": held.seal, "e209_calibration_score_sha256": cal.seal,
        "e209_offset_sha256": release["offset_pin"],
        "e209_inherited_held_aggregate_sha256": lock["upstream_held_decision_sha256"],
        "policy_selected_opaque_order_digest": sha256(bytes(selected.tolist())).hexdigest(),
        "all_three_exact_historical_peer_schedule_and_every_timed_focal": True,
        "fixed_schedule_census": census, "scores_computed_only_from_sealed_references_before_role_join": True,
    }, sync=True)
    return gate_pin, held, held_data, offsets, policy, timing


def score_held_policy(a, design, ready):
    _, e209, _, _, source, e248, _, census, _, lock, original, roster = design
    receipt_pin, held, data, offsets, policy, timing = ready
    base = a.e209 / "held-grade-after-seal-v1" / "source-qualified" / "held"
    held.blind_source = base / "reader-private" / "source.json"
    held.gold = base / "scorer-private" / "labels.json"
    truth, inherited_assignment, nearest = source_gold(held, source, e209)
    require(len(truth) == lock["held_groups"], "qualified source group denominator changed")
    replay_original(data, offsets, truth, inherited_assignment, nearest, e209, original)
    boot = lock["paired_bootstrap"]
    indices = np.random.default_rng(boot["seed"]).integers(len(truth), size=(boot["draws"], len(truth)))
    by_tag = {tag: effects(policy[tag], truth, indices, lock) for tag in roster}
    equivalent = all(by_tag[tag]["hashed_one_view_corrected"]["paired_accuracy_equivalence_passed"] for tag in roster)
    summary = {tag: {"paired_median_sustained_throughput_lift": timing[tag]["paired_median_sustained_throughput_lift"],
                     "practical_threshold_passed": timing[tag]["practical_saturated_throughput_passed"],
                     "workload_p50_p95": {mode: {k: v for k, v in cell.items() if k != "sweep_wall_seconds"}
                                          for mode, cell in timing[tag]["schedules"].items()}}
               for tag in roster}
    matched = {}
    _, kam, dot = roster
    for mode in ("hashed_one_view_corrected", "mirrored_pool"):
        zk, zd = (truth * policy[tag][mode] for tag in (kam, dot))
        matched[mode] = {"paired_accuracy_kam_minus_dot": stats((zk > 0).astype(int) - (zd > 0), indices),
                         "paired_binary_nll_kam_minus_dot": stats(np.logaddexp(0., -zk) - np.logaddexp(0., -zd), indices)}
    return {
        "study": lock["study"], "aggregate_only": True, "held_normalized_title_groups": len(truth),
        "checkpoint_order": list(roster), "adapter_pair_fixed_seed": 731201,
        "score_lock_sha256": digest(HERE / "SCORE_LOCK_E255.json"), "pre_role_admission_sha256": receipt_pin,
        "upstream_e248_cpu_summary_sha256": a.e248_summary[1], "original_e209_full_grade_replayed_exactly": True,
        "original_e209_held_grade_sha256": lock["upstream_held_decision_sha256"],
        "held_selection_or_fitting": False, "per_case_values_written": False,
        "paired_bootstrap": boot, "accuracy_equivalence_edge": lock["equivalence_edge"],
        "accuracy_equivalence_confidence": lock["equivalence_confidence"],
        "primary": "calibrated opaque E248 one-view versus exact pooled two-view, each fixed model",
        "binary_nll_convention": "stable binary NLL after canonical candidate-sign undo with sealed original A/B truth",
        "tie_convention": "exact zero abstains and is incorrect, separately counted",
        "accuracy_all_three_practical_equivalence_passed": equivalent, "by_checkpoint": by_tag,
        "matched_fixed_seed_descriptive_kam_minus_dot": matched,
        "upstream_e248_timing": {"e248_exact_fidelity_all_three_passed": True,
                                 "e248_practical_threshold": e248["sustained_throughput_lift_gate"],
                                 "e248_all_three_practical_saturated_throughput_passed":
                                     all(c["practical_threshold_passed"] for c in summary.values()),
                                 "pretokenized_saturated_schedule": True, "singleton_latency_measured": False,
                                 "timing_applies_sealed_calibration_offset": False,
                                 "calibration_scope": "E255 grades the additional frozen offset arithmetic separately",
                                 "work_units_by_shape": census, "by_checkpoint": summary},
    }


def main(a):
    require(str(a.e209) == "/blue/bala1s/rvalle1/kam_e209_gap_independent_20261202_v1"
            and bool(os.environ.get("SLURM_JOB_ID")) and a.output.is_relative_to("/blue")
            and (a.calibration_run is None or a.calibration_run.is_relative_to(a.e209)),
            "E255 held grading requires the registered HPG custody and output area")
    a.output.mkdir(mode=0o700)
    phase = "pre-role"
    try:
        registered = design_e255()
        ready = pre_role(a, registered)
        phase = "held-grade"
        result = score_held_policy(a, registered, ready)
        print("E255 aggregate", write(a.output / "aggregate.json", result, sync=True), flush=True)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        reason = str(exc) if type(exc) is ValueError else None
        write(a.output / "stop.json", {"study": "E255", "status": phase + "-stop",
                                      "exception_class": type(exc).__name__, "reason": reason,
                                      "aggregate_only": True}, sync=True)
        print("E255 stopped", phase, type(exc).__name__, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--terminal", nargs=2, action="append", metavar=("PATH", "SHA256"), required=True)
    p.add_argument("--e248-summary", nargs=2, metavar=("PATH", "SHA256"), required=True)
    p.add_argument("--e209", type=Path, required=True)
    p.add_argument("--calibration-run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    raise SystemExit(main(p.parse_args()))
