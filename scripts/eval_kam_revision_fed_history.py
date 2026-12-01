#!/usr/bin/env python3
"""Freeze and evaluate a full-history reader on the same Fed archive rows."""

import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

from audit_kam_natural_data import digest
from eval_kam_revision_memory_fed_transfer import PROTOCOL as MEMORY_PROTOCOL, stable
from eval_kam_revision_record_labels import run as run_labels, RENDERINGS
from fit_kam_revision_memory_heads import VIEWS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from score_kam_revision_memory_fed_transfer import load_values, target

PROTOCOL = "kam-ld12-fed-constrained-full-history-v1"
ORDERS = ("chronological", "permuted")
RUNNER = Path(__file__).with_name("eval_kam_revision_record_labels.py")


def quarter(q):
    year, part = divmod(q, 4)
    return f"{year}-Q{part + 1}"


def freeze(work, memory, candidates, candidate_manifest, eligibility, sources):
    lock_path = memory/"revision-fed-transfer-manifest.json"
    lock, source = read(lock_path), read(candidate_manifest)
    m, x = (memory/f"revision-fed-transfer-{part}.json" for part in ("addresses", "inputs"))
    assert lock["protocol"] == MEMORY_PROTOCOL
    assert digest(candidate_manifest) == lock["candidate_manifest_sha256"]
    assert digest(eligibility) == source["eligibility_sha256"]
    assert digest(candidates) == source["candidate_inputs_sha256"]
    assert digest(x) == lock["test_inputs_sha256"] and digest(m) == lock["score_mapping_sha256"]
    values = load_values(sources, eligibility)
    cases, addresses, visible = read(candidates), read(m), read(x)["variants"]["canonical"]
    assert len(cases) == len(addresses) == len(visible) == lock["cases"]

    for policy in ORDERS:
        directory = work/policy
        directory.mkdir(parents=True, exist_ok=True)
        prompts, mapping = [], []
        for case, current, eligible in zip(cases, addresses, visible, strict=True):
            cid = case["id"]
            assert current["id"] == eligible["id"] == cid
            by_pointer = {j+1: tuple(row) for j, row in enumerate(current["row_identities"])}
            request = (
                f"For series {case['series']} observed in {quarter(case['observation'])}, "
                f"find the most recently published record available at the cutoff {quarter(case['cutoff'])}. "
                "The table contains the records available at that cutoff. "
                "Reply with the record ID only. Reply 0 if the series and observation quarter have no matching record."
            )
            for view in VIEWS:
                pointers = [pointer for (pointer, _), flag in zip(eligible["records"], eligible["visible"][view],
                                                                  strict=True) if flag]
                canonical = sorted(pointers, key=lambda pointer: stable(PROTOCOL, cid, by_pointer[pointer]))
                layout = (sorted(pointers, key=lambda pointer: (by_pointer[pointer][2], by_pointer[pointer]))
                          if policy == "chronological" else pointers)
                index = {pointer: j+1 for j, pointer in enumerate(canonical)}
                for rendering in RENDERINGS:
                    table, labels = [], {0: 0}
                    for pointer in layout:
                        label = index[pointer] if rendering == RENDERINGS[0] else len(layout)+1-index[pointer]
                        entity, obs, pub = by_pointer[pointer]
                        table.append(f"{label} | {entity} | {quarter(obs)} | {quarter(pub)} | {values[entity][obs][pub]}")
                        labels[label] = pointer
                    records = "\n".join(table)
                    text = ("Available archive records\nID | Series | Observation quarter | Publication quarter | Value\n"
                            f"{records}\n\n{request}")
                    keys = {"id": cid, "policy": policy, "view": view, "rendering": rendering}
                    prompts.append(keys | {"text": text, "allowed": list(range(len(layout)+1))})
                    mapping.append(keys | {"pointer_by_label": [labels[j] for j in range(len(layout)+1)]})
        p, a = (directory/file for file in ("revision-record-labels-inputs.json", "pointer-mapping.json"))
        write_json(p, prompts)
        write_json(a, mapping)
        write_json(directory/"revision-record-labels-manifest.json", {
            "protocol": PROTOCOL, "producer_sha256": digest(Path(__file__)), "runner_sha256": digest(RUNNER),
            "policy": policy, "prompts_sha256": digest(p), "mapping_sha256": digest(a),
            "oracle_sha256": lock["locked_oracle_sha256"], "memory_manifest_sha256": digest(lock_path),
            "model_manifest_sha256": lock["model_manifest_sha256"], "pairs": len(cases), "rows": len(prompts),
            "development_only": False, "rows_visible_to_both_readers_exact": True,
        })


def validate(work):
    manifest = work/"revision-record-labels-manifest.json"
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL and lock["producer_sha256"] == digest(Path(__file__))
    assert lock["runner_sha256"] == digest(RUNNER) and lock["policy"] == work.name
    return manifest, lock


def score(work, memory, candidates, oracle, eligibility, sources, output):
    memory_manifest = memory/"revision-fed-transfer-manifest.json"
    addresses = memory/"revision-fed-transfer-addresses.json"
    assert digest(addresses) == read(memory_manifest)["score_mapping_sha256"]
    by_case = {row["id"]: row for row in read(candidates)}
    gold = {row["id"]: row["answers"] for row in read(oracle)}
    by_pointer = {row["id"]: [None]+row["row_identities"] for row in read(addresses)}
    assert by_case.keys() == gold.keys() == by_pointer.keys()
    values = load_values(sources, eligibility)
    known = {}
    for case_id, case in by_case.items():
        for view in VIEWS:
            p, payload = target(case, view)
            assert view == "unknown" or payload == Decimal(gold[case_id][view])
            known[case_id,view] = (p or 0, payload)
    result, raw_sha, device, profile = {}, {}, {}, {}
    for policy in ORDERS:
        directory = work/policy
        manifest, lock = validate(directory)
        prediction_file = directory/"revision-record-labels-predictions.json"
        mapping_file = directory/"pointer-mapping.json"
        assert digest(oracle) == lock["oracle_sha256"] and digest(mapping_file) == lock["mapping_sha256"]
        assert digest(memory_manifest) == lock["memory_manifest_sha256"]
        predictions = read(prediction_file)
        assert predictions["protocol"] == PROTOCOL and predictions["manifest_sha256"] == digest(manifest)
        assert len(predictions["scores"]) == lock["rows"]
        assert predictions["checkpoint_program_sha256"] == lock["model_manifest_sha256"]
        device[policy] = predictions["gpu"]
        raw_sha[policy] = digest(prediction_file)
        profile[policy] = {"forward_seconds":sum(predictions["batch_seconds"]),
                           "max_input_tokens":max(r["tokens"] for r in predictions["scores"])}
        keys = ("id", "view", "rendering")
        mapping = {tuple(r[key] for key in keys): r["pointer_by_label"] for r in read(mapping_file)}
        checks = {}
        for row in predictions["scores"]:
            cid, view, rendering = key = tuple(row[k] for k in keys)
            assert key not in checks and row["policy"] == policy
            chosen = mapping[key][row["label"]]
            expected, answer = known[cid,view]
            record = by_pointer[cid][chosen]
            payload = Decimal(values[record[0]][record[1]][record[2]]) if record else None
            wrong = ("null" if not chosen else "same_address_stale"
                     if tuple(record[:2]) == (by_case[cid]["series"],by_case[cid]["observation"])
                     else "wrong_address")
            checks[key] = (chosen == expected, payload == answer, "exact" if chosen == expected else wrong)
        assert checks.keys() == mapping.keys()
        for rendering in RENDERINGS:
            counts = Counter()
            errors = {view:Counter() for view in VIEWS}
            per_series = {}
            for cid in gold:
                before, after, sham, unknown = states = [checks[cid,view,rendering] for view in VIEWS]
                for view,(exact,value,error) in zip(VIEWS,states,strict=True):
                    counts[f"{view}_record"] += exact
                    counts[f"{view}_value"] += value
                    errors[view][error] += 1
                counts["joint_dated_record"] += before[0] and after[0]
                counts["joint_copied_value"] += before[1] and after[1]
                counts["before_after_sham_dated_record"] += all(state[0] for state in states[:3])
                counts["sham_retained_given_before"] += before[0] and sham[0]
                per_series.setdefault(by_case[cid]["series"],Counter())["count"] += 1
                per_series[by_case[cid]["series"]]["exact_pair"] += before[0] and after[0]
            result[f"{policy}:{rendering}"] = {"counts":counts,"errors":errors,"per_series":per_series}
    write_json(output, {"protocol":PROTOCOL,"test_addresses":len(gold),"results":result,"gpu":device,
                        "profile":profile,"private_predictions_sha256":raw_sha})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","run","score"))
    parser.add_argument("work", type=Path)
    for flag in ("memory","candidates","candidate-manifest","eligibility","oracle","sources","model","output"):
        parser.add_argument(f"--{flag}",type=Path)
    parser.add_argument("--batch",type=int,default=32)
    a = parser.parse_args()
    if a.phase == "freeze":
        freeze(a.work,a.memory,a.candidates,a.candidate_manifest,a.eligibility,a.sources)
    elif a.phase == "run":
        assert digest(a.model/"model-sha256.txt") == validate(a.work)[1]["model_manifest_sha256"]
        run_labels(a.work,a.model,a.batch,validator=validate)
    else:
        score(a.work,a.memory,a.candidates,a.oracle,a.eligibility,a.sources,a.output)
