"""Authenticate all continuation scores before opening any official answer labels."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import ceil, isfinite, log
import os
from pathlib import Path
from unicodedata import normalize
from zipfile import ZipFile

import numpy as np

from common import checked, digest, key, require, write
from release_e233 import BASE, ROLES, SEEDS, checked_role, design, gate_cli, pins, role_assignments


def source_gold(a, src, lock, qual):
    role_root = a.source_root / a.role
    blind = checked(role_root / "reader-private/source.json", src["qualified_blind_source_sha256"])
    joined = checked(role_root / "scorer-private/join.json", src["qualified_scorer_join_sha256"])
    n = src["rows"]
    require(all(r["study"] == lock["source_study"] and r["role"] == a.role and r["rows"] == len(r["records"]) == n
                for r in (blind, joined)), "private qualification joins differ")
    verify = qual["member_reads"][a.role]
    require(a.archive.stat().st_size == lock["archive_bytes"] and digest(a.archive) == lock["archive_sha256"],
            "changed official WinoGrande archive digest or size")
    with ZipFile(a.archive) as data:
        ns = data.getinfo(verify["member"])
        ls = data.getinfo(verify["scorer_reserved_member"])
        require(0 < ls.file_size <= 100000 and ls.file_size == verify["scorer_reserved_bytes"]
                and f"{ls.CRC:08x}" == verify["scorer_reserved_crc32"] and 0 < ns.file_size <= 8000000,
                "original label sidecar metadata was changed")
        language = data.read(ns)
        whole_labels = data.read(ls).decode("ascii").splitlines()
    require(sha256(language).hexdigest() == verify["inflated_sha256"],
            "official normalized source bytes differ")
    items = [json.loads(line) for line in language.decode("utf-8-sig").splitlines()]
    require(len(items) == len(whole_labels) == verify["rows"]
            and all(x in ("1", "2") and y["answer"] == x for x, y in zip(whole_labels, items, strict=True)),
            "native source labels and independent official sidecar disagree")

    def lexical_key(text):
        return (" ".join(normalize("NFKC", text).casefold().split()), text)

    gold, lexical, groups = [], [], []
    ordinals = set()
    for i, (a_row, g_row) in enumerate(zip(blind["records"], joined["records"], strict=True)):
        at = g_row["publisher_ordinal"]
        require(type(at) is int and 0 <= at < len(items) and at not in ordinals, "wrong original WinoGrande row ordinal")
        ordinals.add(at)
        native = items[at]
        words = [native["option1"], native["option2"]]
        require(a_row["id"] == g_row["id"] == i and g_row["publisher_qid"] == native["qID"]
                and a_row["sentence"] == native["sentence"] and a_row["options"] == words,
                "official candidate and joined evaluation row differ")
        gold.append(int(native["answer"]) - 1)
        value = list(map(lexical_key, words))
        require(value[0] != value[1], "lexical control cannot break identical exact options")
        lexical.append(int(value[1] < value[0]))
        groups.append(g_row["component"])
    if a.role == "held":
        require(ordinals == set(range(len(items))), "complete publisher validation is mandatory")
    require(len(set(groups)) == qual["source_roles"][a.role]["selected_components"], "source group mapping differs")
    return np.asarray(gold), np.asarray(lexical), groups


def score_authentication(a, src, cfg, lock, models):
    expected = [key(c) for c in role_assignments(cfg, a.role)]
    found, terminals, benchmark_runtime = {}, {}, {}
    lim = lock["limits"]
    expected_shapes = {str(g["ceil"]): ceil(g["rows"] / 8) for g in src["shapes"]}
    envelope = {"study": lock["study"], "role": a.role, "role_source_receipt_sha256": a.source_pin}
    for location, terminal_pin in a.terminal:
        p = Path(location)
        t = checked(p, terminal_pin)
        tag = t["tag"]
        require(tag in expected and tag not in found and all(t[k] == v for k, v in envelope.items())
                and t["status"] == "sealed-complete" and t["labels_consumed"] is False
                and 0 < t["elapsed_seconds"] <= lim["application_s"], "bad or duplicated continuation terminal")
        run = checked(p.parent / "private-suffix-scores.json", t["private_score_sha256"])
        g = checked(p.parent / "generated-admission.json", run["admission_sha256"])
        require(all(r[k] == v for r in (run, g) for k, v in envelope.items()) and g["tag"] == run["tag"] == tag
                and run["frozen_protocol_pins"] == pins() and run["reader_wire_sha256"] == src["reader_wire_sha256"]
                and run["calibration_decision_sha256"] == a.calibration_pin and run["runtime"] == cfg["runtime"]
                and run["model_adapter_sha256"] == models[tag]["adapter_sha256"] and run["labels_consumed"] is False
                and 0 < max(run["peak"].values()) <= lim["peak_bytes"], "private scores did not bind to exact inference plan")
        check = g["generated_causal_and_fp32_likelihood_canary"]
        require(g["admitted"] is True and g["native_wire_opened"] is False
                and 0 < g["projected_all_in_s"] <= lim["projection_cap_s"]
                and 0 < max(g["memory"].values()) <= lim["peak_bytes"]
                and check["left_pad_and_all_key_positions_exact"] is True and check["future_gold_causal_isolation"] is True
                and check["full_stock_exact_greedy"] is True and set(g["warmed_shapes"]) == set(expected_shapes)
                and check["projection_checks"]["full"]["logits_dtype"] == "torch.bfloat16", "generated role admission invalid")
        require(set(run["timing"]) == set(expected_shapes), "shape count changed")
        for w, batches in expected_shapes.items():
            a_shape, inference = g["warmed_shapes"][w], run["timing"][w]
            require(a_shape["generated_candidate_map_permutation_exact"] is True
                    and a_shape["generated_B8_same_shape_repeat_exact"] is True
                    and a_shape["planned_native_batches"] == inference["batches"] == batches
                    and inference["exact_first_batch_repeats"] == lim["native_repeat_batches_per_width"]
                    and 0 < inference["host_max_s"] <= inference["host_total_s"] <= t["elapsed_seconds"],
                    "timed native or generated repeat quantities changed")
        rows = run["candidate_scores"]
        require([(r["id"], r["candidate"]) for r in rows] == [(i, c) for i in range(src["rows"]) for c in (0, 1)]
                and all(set(r) == {"id", "candidate", "suffix_nll", "suffix_tokens"}
                        and type(r["suffix_tokens"]) is int and r["suffix_tokens"] > 0
                        and isfinite(r["suffix_nll"]) and r["suffix_nll"] >= 0 for r in rows), "typed score map incomplete")
        vals = np.asarray([r["suffix_nll"] for r in rows], dtype=np.float64).reshape(-1, 2)
        terms = np.asarray([r["suffix_tokens"] for r in rows], dtype=np.int64).reshape(-1, 2)
        require(terms.max() <= max(g["max_target_tokens"] for g in src["shapes"]), "target token cap exceeded")
        if found:
            require(np.array_equal(terms, next(iter(found.values()))[1]), "target alignment changed across checkpoints")
        found[tag] = vals, terms
        terminals[tag] = terminal_pin
        benchmark_runtime[tag] = {"generated_projected_s": g["projected_all_in_s"], "elapsed_s": t["elapsed_seconds"],
                                  "gpu_device_peaks": run["peak"], "native_sync_time_by_width": run["timing"]}
    require(set(found) == set(expected) and len(set(terminals.values())) == len(expected), "missing selected checkpoint seals")
    index_digest = sha256((json.dumps(terminals, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    return {tag: found[tag] for tag in expected}, index_digest, benchmark_runtime


def measure(scores, tokens, target):
    row = np.arange(len(target))
    exact = scores[row, target] < scores[row, 1 - target]
    canonical = np.argmin(scores, axis=1) == target
    tied = scores[:, 0] == scores[:, 1]
    signed = scores[row, 1 - target] - scores[row, target]
    require(np.array_equal(exact, signed > 0) and np.array_equal(canonical, exact | (tied & (target == 0))),
            "strict or original argmax tie handling changed")
    return {"strict_correct": exact, "canonical_first_tie_correct": canonical, "tied": tied,
            "binary_nll": np.logaddexp(0, -signed), "gold_suffix_nll": scores[row, target],
            "gold_suffix_tokens": tokens[row, target]}


def points(data):
    n = len(data["strict_correct"])
    out = {k: {"count": int(data[k].sum()), "rate": float(data[k].mean())}
           for k in ("strict_correct", "canonical_first_tie_correct", "tied")}
    out.update({"rows": n, "binary_nll": float(data["binary_nll"].mean()),
                "gold_suffix_nll": float(data["gold_suffix_nll"].mean()),
                "gold_suffix_tokens": int(data["gold_suffix_tokens"].sum()),
                "gold_suffix_per_token_nll_descriptive": float(data["gold_suffix_nll"].sum() / data["gold_suffix_tokens"].sum())})
    return out


def paired_metrics(by_tag, groups, lock):
    family = {g: i for i, g in enumerate(sorted(set(groups)))}
    index = np.asarray([family[g] for g in groups])
    sizes = np.bincount(index)
    b = lock["bootstrap"]
    rng = np.random.default_rng(b["seed"])
    draws = rng.integers(0, len(sizes), size=(b["draws"], len(sizes)))
    denominator = sizes[draws].sum(axis=1)
    tags = {arm: [f"{s}-lower_lr_kl05-{arm}" for s in SEEDS] for arm in ("kam", "dot")}

    def paired(metric):
        sample = np.stack([by_tag[k][metric].astype(float) - by_tag[d][metric].astype(float)
                           for k, d in zip(tags["kam"], tags["dot"], strict=True)])
        sums = np.bincount(index, weights=sample.mean(axis=0))
        replicate = sums[draws].sum(axis=1) / denominator
        return {"point": float(sample.mean()), "per_fixed_seed": sample.mean(axis=1).tolist(),
                "conditional_95": np.quantile(replicate, (0.025, 0.975)).tolist(),
                "conditional_90": np.quantile(replicate, (0.05, 0.95)).tolist()}

    effects = {k: paired(k) for k in ("strict_correct", "canonical_first_tie_correct", "binary_nll", "gold_suffix_nll")}
    for arm in ("kam", "dot"):
        effects[f"{arm}_absolute"] = points({m: np.concatenate([by_tag[tag][m] for tag in tags[arm]]) for m in by_tag[BASE]})
    effects["bootstrap"] = {**b, "components": len(sizes), "fixed_seed_order": list(SEEDS)}
    return effects


def main(a):
    cfg, lock, models, qual = design()
    src = checked_role(a, cfg, lock, qual)
    scores, terminal_digest, timing = score_authentication(a, src, cfg, lock, models)
    truth, comparator, groups = source_gold(a, src, lock, qual)
    by_tag = {tag: measure(rank, lengths, truth) for tag, (rank, lengths) in scores.items()}
    count = int(np.count_nonzero(truth == comparator))
    n = src["rows"]
    answer = {"study": lock["study"], "role": a.role, "rows": n, "aggregate_only": True,
              "frozen_protocol_pins": pins(), "source_role_receipt_sha256": a.source_pin,
              "calibration_decision_sha256": a.calibration_pin,
              "checkpoint_terminal_index_sha256": terminal_digest, "scored_checkpoint_tags": list(scores),
              "publisher_inline_and_sidecar_labels_equal": True, "native_leaderboard_labels_read": False,
              "held_token_or_source_rows_read": a.role == "held", "labels_read_after_all_score_seals": True,
              "no_orientation_calibration_or_threshold_fit": True,
              "fair_chance_controls": {"uniform_accuracy": 0.5, "uniform_binary_nll": log(2),
                                       "invariant_choice_correct": count, "invariant_choice_accuracy": count / n,
                                       "always_option_1_correct": int(np.count_nonzero(truth == 0))},
              "by_checkpoint": {tag: points(data) for tag, data in by_tag.items()}, "descriptive_inference": timing}
    if a.role == "calibration":
        yes = answer["by_checkpoint"][BASE]["strict_correct"]["count"]
        answer["competence"] = {"untouched_strict_correct": yes, "untouched_strict_accuracy": yes / n,
                                "invariant_choice_correct": count, "invariant_choice_accuracy": count / n,
                                "passed": bool(yes / n >= lock["calibration_threshold_strict"] and yes > count)}
    else:
        answer["matched_held"] = paired_metrics(by_tag, groups, lock)
    print("E233 sealed aggregate continuation grade", write(a.output, answer, sync=True))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=ROLES, required=True)
    for name in ("source", "source-root", "archive", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--source-pin", required=True)
    p.add_argument("--terminal", nargs=2, metavar=("PATH", "SHA256"), action="append", required=True)
    gate_cli(p)
    main(p.parse_args())
