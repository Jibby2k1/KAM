"""Fit neutral WinoGrande offsets and grade only after role and score seals."""

from argparse import ArgumentParser
from math import isfinite, log
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_e209 import means
from common import checked, digest, require, write
from release_e224 import BASE, ROLES, SEEDS, calibration_offsets, checked_role, design, gap_offsets, pins, release, release_cli
from serve_e224 import shape_batches

CANARY = ("scalar_truth_table_exact", "full_stock_choice_tie_exact", "masked_id_bitwise_invariant",
          "unmasked_positive", "future_causal_bitwise_invariant")


def authenticated(a, cfg, lock, models, qualification):
    src = checked_role(a, cfg, lock, qualification)
    release(a, lock, models, src)
    stamp = checked(a.run / "terminal.json", a.terminal_pin)
    seal = checked(a.run / "score-seal.json", a.seal)
    limits = lock["limits"]
    require(stamp["study"] == seal["study"] == lock["study"] and stamp["role"] == seal["role"] == a.role
            and stamp["status"] == "sealed-complete" and stamp["score_seal_sha256"] == a.seal
            and 0 < stamp["elapsed_seconds"] <= limits["application_s"]
            and seal["frozen_protocol_pins"] == pins() and seal["source_receipt_sha256"] == a.source_pin
            and seal["reader_wire_sha256"] == src["reader_wire_sha256"] and seal["runtime"] == cfg["runtime"]
            and seal["offsets_sha256"] == src["offsets_sha256"] and seal["calibration_decision_sha256"] == src["calibration_decision_sha256"]
            and seal["complete"] is True and seal["all_native_access_after_generated_admission"] is True
            and seal["scorer_labels_available"] is False, "invalid score and terminal role custody")
    admission = checked(a.run / "generated-admission.json", seal["admission_sha256"])
    shape = {str(w): n for w, n in shape_batches(src, cfg).items()}
    require(admission["study"] == lock["study"] and admission["role"] == a.role
            and admission["source_pin"] == a.source_pin and admission["go"] is True and admission["wire_opened"] is False
            and admission["shape_body_batches_before_fixed_width_repeats"] == shape
            and 0 < admission["all_in_projected_seconds"] <= limits["max_projected_s"]
            and 0 < admission["peak_bytes"] <= limits["allocator_cap_bytes"]
            and set(admission["checkpoints"]) == set(seal["scores"]) == set(models), "invalid pre-wire generated admission")
    data = {}
    for tag, descriptor in models.items():
        fixtures = admission["checkpoints"][tag]["generated_e191_canary"]
        require(all(fixtures[k] is True for k in CANARY), "missing generated causal score checks")
        scores = checked(a.run / f"private-{tag}.json", seal["scores"][tag])
        require(scores["study"] == lock["study"] and scores["role"] == a.role and scores["tag"] == tag
                and scores["score_source_pin"] == a.source_pin and scores["reader_wire_sha256"] == src["reader_wire_sha256"]
                and scores["adapter_sha256"] == descriptor["adapter_sha256"]
                and 0 < max(scores["peak"].values()) <= limits["allocator_cap_bytes"]
                and set(scores["timing"]) == set(shape), "checkpoint output provenance differs")
        require(all(t["batches"] == shape[w] and t["repeat_bitwise_equal"] is True
                    and len(t["repeat_batch_times_s"]) == lock["native_repeat_first_batch_per_width"]
                    and all(isfinite(v) and v > 0 for v in t["repeat_batch_times_s"])
                    for w, t in scores["timing"].items()), "native batch repeat integrity differs")
        rows = scores["by_view"]
        require([(r["id"], r["view"]) for r in rows] == [(i, v) for i in range(src["rows"]) for v in (0, 1)]
                and all(set(r) == {"id", "view", "label_logits"} for r in rows), "incomplete exact mirror score roster")
        columns = np.asarray([r["label_logits"] for r in rows], dtype=np.float64)
        require(columns.shape == (src["presentations"], 2) and np.all(np.isfinite(columns)),
                "malformed or nonfinite sealed letter scores")
        data[tag] = (columns[:, 0] - columns[:, 1]).reshape(-1, 2)
    return src, data


def fit(a, cfg, lock, models, qualification):
    require(a.role == "calibration", "offset fitting only uses original calibration role")
    receipt, score = authenticated(a, cfg, lock, models, qualification)
    fit = {"study": lock["study"], "role": a.role, "rows": receipt["rows"], "frozen_protocol_pins": pins(),
           "method": "mean raw two-order common center", "calibration_score_seal_sha256": a.seal,
           "calibration_source_receipt_sha256": a.source_pin,
           "offsets": means(score), "labels_opened": False}
    require(all(isfinite(v) for v in fit["offsets"].values()), "nonfinite fitted neutral center")
    print("E224 sealed label-free WinoGrande offsets", write(a.output, fit, sync=True))


def invariant_pick(a, b):
    from unicodedata import normalize
    def order(term):
        return (" ".join(normalize("NFKC", term).casefold().split()), term)
    require(order(a) != order(b), "canonical candidate comparator tied")
    return 1 if order(a) < order(b) else -1


def reopen_official_role(a, lock, qualification):
    """Run from the scorer only, after the role, offset, and score seals bind."""
    raw = qualification["member_reads"][a.role]
    require(a.archive.stat().st_size == lock["archive_bytes"] and digest(a.archive) == lock["archive_sha256"],
            "official archive changed before sealed score grading")
    official = []
    with ZipFile(a.archive) as archive:
        info, y_info = (archive.getinfo(raw[k]) for k in ("member", "scorer_reserved_member"))
        require(y_info.file_size == raw["scorer_reserved_bytes"] and f"{y_info.CRC:08x}" == raw["scorer_reserved_crc32"]
                and 0 < y_info.file_size <= 100000, "reserved native label sidecar metadata changed")
        text = archive.read(info)
        y = archive.read(y_info).decode("ascii").splitlines()
        from hashlib import sha256
        import json
        require(sha256(text).hexdigest() == raw["inflated_sha256"], "qualified native raw source member changed")
        for n, line in enumerate(text.decode("utf-8-sig").split("\n")):
            if n == len(y) and line == "":
                break
            item = json.loads(line)
            require(n < len(y) and y[n] in ("1", "2") and item["answer"] == y[n],
                    "original list and native JSONL labels differ")
            official.append(item)
    require(len(official) == len(y) == raw["rows"], "original official label denominator differs")
    return official


def open_gold(a, receipt, lock, qualification):
    source = a.source_root / a.role
    rows = checked(source / "reader-private/source.json", receipt["qualified_blind_source_sha256"])
    join = checked(source / "scorer-private/join.json", receipt["qualified_scorer_join_sha256"])
    original = reopen_official_role(a, lock, qualification)
    n = receipt["rows"]
    require(all(x["study"] == lock["source_study"] and x["role"] == a.role and x["rows"] == len(x["records"]) == n
                for x in (rows, join)), "wrong role-specific private join")
    truth, orientation, baseline, groups = [], [], [], []
    ordinals = set()
    for i, (row, label) in enumerate(zip(rows["records"], join["records"], strict=True)):
        position = label["publisher_ordinal"]
        require(type(position) is int and 0 <= position < len(original) and position not in ordinals, "invalid native ordinal")
        ordinals.add(position)
        item = original[position]
        require(row["id"] == label["id"] == i and item["qID"] == label["publisher_qid"]
                and item["sentence"] == row["sentence"] and [item["option1"], item["option2"]] == row["options"]
                and row["fixed_one_pass_order"] == label["fixed_one_pass_order"]
                and row["fixed_one_pass_order"] in ("forward", "mirror"), "joined original row bytes or orientation differ")
        truth.append(1 if item["answer"] == "1" else -1)
        orientation.append(row["fixed_one_pass_order"] == "forward")
        baseline.append(invariant_pick(*row["options"]))
        groups.append(label["component"])
    require(len(set(groups)) == qualification["source_roles"][a.role]["selected_components"],
            "qualified cluster mapping differs")
    if a.role == "held":
        require(ordinals == set(range(len(original))), "held grade must use the complete original development split")
    return np.asarray(truth), np.asarray(orientation), np.asarray(baseline), groups


def measures(raw, truth, forward, wino, gap):
    f, m = raw.T
    pooled = truth * ((f - m) / 2)
    decisions = {"raw_pooled": pooled}
    both = {}
    for kind, shift in (("raw", 0.), ("wino", wino), ("gap", gap)):
        zf, zm = truth * (f - shift), truth * (shift - m)
        decisions[f"{kind}_forward"] = zf
        decisions[f"{kind}_mirror"] = zm
        decisions[f"{kind}_assigned_one_pass"] = np.where(forward, zf, zm)
        both[f"{kind}_strict_both"] = (zf > 0) & (zm > 0)
        require(np.allclose(pooled, (zf + zm) / 2, atol=1e-12, rtol=0)
                and not np.any(both[f"{kind}_strict_both"] & (pooled <= 0)), "offset pooling identity failed")
    events = {name: v > 0 for name, v in decisions.items()} | both
    events["raw_oracle_any_order"] = events["raw_forward"] | events["raw_mirror"]
    events["raw_order_loss_unconditional"] = events["raw_pooled"] & ~events["raw_strict_both"]
    require(np.array_equal(events["raw_pooled"], events["raw_strict_both"] | events["raw_order_loss_unconditional"]),
            "raw strict-pool decomposition failed")
    nll = {name: np.logaddexp(0., -v) for name, v in decisions.items()}
    ties = {name: v == 0 for name, v in decisions.items()}
    return {"correct": events, "nll": nll, "ties": ties}


def point(panel):
    events = panel["correct"]
    n = len(events["raw_pooled"])
    return {name: {"correct": int(a.sum()), "denominator": n, "accuracy": float(a.mean()),
                   **({"ties": int(panel["ties"][name].sum()), "binary_nll": float(panel["nll"][name].mean())}
                      if name in panel["nll"] else {})} for name, a in events.items()}


def interval(v, cluster, lock):
    v = np.atleast_2d(np.asarray(v, dtype=np.float64))
    ids = {label: i for i, label in enumerate(sorted(set(cluster)))}
    group = np.array([ids[g] for g in cluster])
    sizes = np.bincount(group)
    total_by_component = np.bincount(group, weights=v.mean(axis=0))
    bootstrap = lock["bootstrap"]
    rng = np.random.default_rng(bootstrap["seed"])
    estimates = []
    for begin in range(0, bootstrap["draws"], 256):
        draw = rng.integers(0, len(ids), size=(min(256, bootstrap["draws"] - begin), len(ids)))
        estimates.append(total_by_component[draw].sum(axis=1) / sizes[draw].sum(axis=1))
    boot = np.concatenate(estimates)
    return {"point": float(v.mean()), "conditional_95": np.quantile(boot, [.025, .975]).tolist(),
            "conditional_90": np.quantile(boot, [.05, .95]).tolist(), "per_fixed_seed": v.mean(axis=1).tolist()}


def held_decisions(by_tag, groups, lock):
    tags = {"untouched": [BASE], **{arm: [f"{s}-lower_lr_kl05-{arm}" for s in SEEDS] for arm in ("kam", "dot")}}
    metrics = ("raw_strict_both", "raw_pooled", "raw_order_loss_unconditional")
    band = lock["equivalence_tolerance"]
    def equal(model_contrast):
        lo, hi = model_contrast["conditional_90"]
        return -band < lo <= hi < band

    def vec(arm, kind, name):
        return np.stack([by_tag[tag][kind][name] for tag in tags[arm]]).astype(float)

    matched = {m: interval(vec("kam", "correct", m) - vec("dot", "correct", m), groups, lock) for m in metrics}
    strict = matched["raw_strict_both"]
    matched["raw_strict_replication_passed"] = (strict["point"] >= lock["strict_replication_minimum"]
                                               and strict["conditional_95"][0] > 0
                                               and all(x > 0 for x in strict["per_fixed_seed"]))
    matched["raw_pooled_equivalence_passed"] = equal(matched["raw_pooled"])
    matched["raw_pooled_binary_nll"] = interval(vec("kam", "nll", "raw_pooled") - vec("dot", "nll", "raw_pooled"),
                                                groups, lock)
    variants = {}
    for arm in tags:
        out = {}
        for shift in ("wino", "gap"):
            label = f"{shift}_assigned_one_pass"
            pair = vec(arm, "correct", label) - vec(arm, "correct", "raw_pooled")
            acc = interval(pair, groups, lock)
            gain = vec(arm, "correct", label) - vec(arm, "correct", "raw_assigned_one_pass")
            loss = vec(arm, "nll", label) - vec(arm, "nll", "raw_pooled")
            out[shift] = {"one_pass_minus_pool_accuracy": acc, "equivalence_passed": equal(acc),
                          "one_pass_minus_raw_assigned_accuracy": interval(gain, groups, lock),
                          "one_pass_minus_pool_nll": interval(loss, groups, lock),
                          "one_pass_pooled_correctness_disagreements": int(np.count_nonzero(pair))}
        variants[arm] = out
    by_arm = {}
    for arm, items in tags.items():
        kind = {}
        for name in ("correct", "nll", "ties"):
            kind[name] = {key: np.concatenate([by_tag[tag][name][key] for tag in items])
                          for key in by_tag[items[0]][name]}
        by_arm[arm] = point(kind)
    return {"matched": matched, "prospective_offsets": variants, "by_arm": by_arm,
            "bootstrap": lock["bootstrap"], "component_count": len(set(groups)), "fixed_seed_order": list(SEEDS)}


def grade(a, cfg, lock, models, qualification):
    if a.role == "held":
        require(a.fitted == a.offset_file and a.fitted_pin == a.offset_pin,
                "held grade Wino centers must be the same held release commitment")
    receipt, score = authenticated(a, cfg, lock, models, qualification)
    fitted = calibration_offsets(a.fitted, a.fitted_pin, lock, models)
    cal = a.role == "calibration"
    if cal:
        require(fitted["calibration_score_seal_sha256"] == a.seal
                and fitted["calibration_source_receipt_sha256"] == a.source_pin,
                "calibration offsets must precede same-role official label opening")
    gap = gap_offsets(lock, models)
    truth, orientation, canon, clusters = open_gold(a, receipt, lock, qualification)
    seen = {tag: measures(z, truth, orientation, fitted["offsets"][tag], gap[tag]) for tag, z in score.items()}
    n = receipt["rows"]
    result = {"study": lock["study"], "role": a.role, "rows": n,
              "frozen_protocol_pins": pins(), "aggregate_only": True, "labels_read_after_score_and_offset_seals": True,
              "score_seal_sha256": a.seal, "source_receipt_sha256": a.source_pin,
              "calibration_offsets_sha256": a.fitted_pin, "zero_shot_gap_offsets_sha256": lock["gap_transfer_offsets_sha256"],
              "inference_consumed_no_labels": True, "leaderboard_opened": False,
              "publisher_sidecar_labels_equal": True, "original_split_labels_checked": qualification["member_reads"][a.role]["rows"],
              "chance_control": {"fair_random_expected_accuracy": .5, "fair_random_binary_nll": log(2),
                                 "invariant_lexical_correct": int((canon == truth).sum()),
                                 "always_native_option_1_correct": int((truth == 1).sum())},
              "by_checkpoint": {tag: point(x) for tag, x in seen.items()}}
    if cal:
        c = int(seen[BASE]["correct"]["raw_pooled"].sum())
        baseline = result["chance_control"]["invariant_lexical_correct"]
        pooled, comparison = c / n, baseline / n
        result["competence"] = {"untouched_pooled_correct": c, "invariant_choice_correct": baseline,
                                "untouched_pooled_accuracy": pooled, "invariant_choice_accuracy": comparison,
                                "passed": (pooled >= lock["min_untouched_pooled"]
                                           and pooled - comparison > lock["min_untouched_margin_over_invariant_choice"])}
    else:
        result["held_decisions"] = held_decisions(seen, clusters, lock)
        result["calibration_decision_sha256"] = a.dev_pin
    print("E224 sealed aggregate decision", write(a.output, result, sync=True))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("fit", "grade"):
        q = sub.add_parser(action)
        q.add_argument("--role", choices=ROLES, required=True)
        for name in ("source", "run", "output"):
            q.add_argument("--" + name, type=Path, required=True)
        for name in ("source-pin", "seal", "terminal-pin"):
            q.add_argument("--" + name, required=True)
        release_cli(q)
        if action == "grade":
            for name in ("source-root", "archive", "fitted"):
                q.add_argument("--" + name, type=Path, required=True)
            q.add_argument("--fitted-pin", required=True)
    args = p.parse_args()
    (fit if args.action == "fit" else grade)(args, *design())
