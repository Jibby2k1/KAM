#!/usr/bin/env python3
"""Run the fixed Llama reader on development-only archival update views."""

import argparse
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-natural-update-reader-dev-v1"
VIEWS = ("before", "after", "sham")
POLICIES = ("full-ordered", "full-permuted", "suffix-only")
DISTRACTORS = 12
MAX_INPUT_TOKENS = 4096
MAX_NEW_TOKENS = 20
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def hashed(value):
    return sha256(str(value).encode()).hexdigest()


def observation(value):
    year, month = divmod(value, 12)
    return f"{year:04d}-{month+1:02d}"


def record_text(row):
    country, month, publication, _, value = row
    return f"{country} | {observation(month)} | {date.fromordinal(publication).isoformat()} | {value}"


def prompt(suffix, records):
    prefix = "Archive records available at the query cutoff\nCountry | Observation month | Publication date | Value\n"
    return prefix + "\n".join(record_text(row) for row in records) + "\n\n" + suffix


def visible(rows, cutoff):
    return [tuple(row) for row in rows if row[2] <= cutoff and row[3] <= cutoff]


def pick_distractors(case, catalog):
    cutoff = case["publication_and_knowledge_cutoff"]
    year, month = map(int, case["observation"].split("-"))
    target = (case["country"], year*12+month-1)
    intrinsic = {tuple(row[:3]) for row in case["memory_events"]}
    groups = defaultdict(list)
    for row in catalog[case["indicator"]]:
        if row[:2] != target and row[:3] not in intrinsic and max(row[2:4]) <= cutoff:
            groups[row[:2]].append(row)
    def rank(row):
        different_country, different_month = row[0] != target[0], row[1] != target[1]
        return (different_country and different_month, abs(row[1]-target[1]), cutoff-row[2],
                hashed((PROTOCOL, case["id"], row[:3])))
    group_minima = [min(rows, key=rank) for rows in groups.values()]
    assert len(group_minima) >= DISTRACTORS
    return sorted(group_minima, key=rank)[:DISTRACTORS]


def freeze(work, inputs, feasibility, archives):
    from audit_kam_revision_update_views import materialize
    from prepare_kam_revision_update_pairs import inspect

    source = read(feasibility)
    assert source["split"] == "feasibility_only" and digest(inputs) == source["inputs_sha256"]
    cases = read(inputs)
    assert len(cases) == source["pairs"]
    catalog = defaultdict(set)
    for archive, pinned in zip(archives, source["sources"], strict=True):
        assert digest(archive) == pinned["source_sha256"]
        indicator = pinned["indicator"]
        updated, _, histories = inspect(archive, indicator, pinned["countries"])
        assert updated == pinned["as_of"]
        for (country, month), rows in histories.items():
            catalog[indicator].update((country, month, pub, pub, val) for pub, val in rows)
    requests = []
    for case in cases:
        cid = case["id"]
        assert hashed(case["request"]) == case["request_sha256"]
        suffix = case["request"] + "\nReply with only one decimal number, or UNKNOWN if there is no matching record."
        requests.append({"id": cid, "policy": "suffix-only", "view": "shared", "text": prompt(suffix, []),
                         "record_count": 0})
        distractors = pick_distractors(case, catalog)
        cutoff = case["publication_and_knowledge_cutoff"]
        observation_month = case["observation"]
        for view in VIEWS:
            state = visible(materialize(case, view), cutoff) + distractors
            assert len({row[:3] for row in state}) == len(state)
            assert sum(row[0] == case["country"] and observation(row[1]) == observation_month for row in state)
            for policy in POLICIES[:2]:
                if policy == "full-ordered":
                    state_order = sorted(state, key=lambda r: (r[2], r[0], r[1]))
                else:
                    state_order = sorted(state, key=lambda r: hashed((PROTOCOL, cid, r[:3])))
                requests.append({"id": cid, "policy": policy, "view": view, "text": prompt(suffix, state_order),
                                 "record_count": len(state_order)})
    work.mkdir(parents=True, exist_ok=True)
    frozen = work / "revision-reader-dev-inputs.json"
    write_json(frozen, requests)
    write_json(work / "revision-reader-dev-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "development_only": True,
        "feasibility_manifest_sha256": digest(feasibility), "frozen_prompts_sha256": digest(frozen),
        "sealed_oracle_sha256": source["oracle_sha256"], "pairs": len(cases), "presentations": len(requests),
        "history_distractors_per_case": DISTRACTORS, "max_input_tokens": MAX_INPUT_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
    })


def identity(work):
    m = work / "revision-reader-dev-manifest.json"
    lock = read(m)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    return m, lock


def run(work, model_root, batch):
    import torch

    from eval_kam_pretrained import generate
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import AdapterStack

    manifest, lock = identity(work)
    inp = work / "revision-reader-dev-inputs.json"
    assert digest(inp) == lock["frozen_prompts_sha256"]
    requests = read(inp)
    model, tokenizer = load_registered_model(model_root)
    stack = AdapterStack(model, "pretrained")
    strings = [tokenizer.apply_chat_template([{"role": "user", "content": r["text"]}],
                tokenize=False, add_generation_prompt=True) for r in requests]
    tokens = tokenizer(strings, add_special_tokens=False)["input_ids"]
    assert max(map(len, tokens)) <= lock["max_input_tokens"]
    order = sorted(range(len(tokens)), key=lambda i: (len(tokens[i]), i))
    answers, batches = [], []
    for offset in range(0, len(order), batch):
        indices = order[offset:offset+batch]
        trace = []
        started = perf_counter()
        completions = generate(model, stack, tokenizer, [tokens[i] for i in indices], "gsm8k",
                               max_new_tokens=lock["max_new_tokens"], trace=trace, stop_on_content=False)
        torch.cuda.synchronize()
        elapsed = perf_counter()-started
        batches.append({"rows": len(indices), "wall_seconds": elapsed})
        for i, value, (generated, stop) in zip(indices, completions, trace, strict=True):
            case = requests[i]
            answers.append({"id": case["id"], "policy": case["policy"], "view": case["view"],
                            "completion": value, "input_tokens": len(tokens[i]), "output_tokens": len(generated),
                            "stop": stop})
        if offset % (4*batch) == 0:
            print(offset+len(indices), len(order), flush=True)
    write_json(work / "revision-reader-dev-predictions.json", {
        "protocol": PROTOCOL, "manifest_sha256": digest(manifest), "device": torch.cuda.get_device_name(),
        "model": model_identity(model_root)[:2], "checkpoints_sha256": digest(model_root / "model-sha256.txt"),
        "rows": answers, "batches": batches,
    })


def parse(text):
    cleaned = text.strip()
    if cleaned.upper() in ("UNKNOWN", "UNKNOWN."):
        return "abstain", None
    if not DECIMAL.fullmatch(cleaned):
        return "invalid", None
    try:
        return "number", Decimal(cleaned)
    except InvalidOperation:
        return "invalid", None


def summarize(work, oracle, output):
    manifest, lock = identity(work)
    assert digest(oracle) == lock["sealed_oracle_sha256"]
    raw = work / "revision-reader-dev-predictions.json"
    result = read(raw)
    assert result["manifest_sha256"] == digest(manifest) and result["protocol"] == PROTOCOL
    labels = {x["id"]: x["answers"] for x in read(oracle)}
    answers = {}
    receipts = []
    for cell in result["rows"]:
        k = (cell["id"], cell["policy"], cell["view"])
        assert k not in answers and cell["id"] in labels
        answer = parse(cell["completion"])
        answers[k] = answer
        receipts.append({key: cell[key] for key in ("id", "policy", "view", "input_tokens", "output_tokens", "stop")} |
                        {"type": answer[0]})
    assert len(answers) == lock["presentations"]
    groups = {}
    pairwise = defaultdict(dict)
    for policy in POLICIES:
        measures = Counter()
        for key, gold in labels.items():
            row = {v: answers[key, policy, "shared" if policy == "suffix-only" else v] for v in VIEWS}
            correct = {v: row[v][1] is not None and row[v][1] == Decimal(gold[v]) for v in VIEWS}
            for view, (status, value) in row.items():
                measures[f"{view}_correct"] += correct[view]
                measures[f"{view}_{status}"] += 1
            pair = correct["before"] and correct["after"]
            pairwise[key][policy] = pair
            measures["joint_before_after"] += pair
            measures["joint_all_three"] += pair and correct["sham"]
            measures["changed_prediction"] += row["before"] != row["after"]
            measures["stable_sham_prediction"] += row["before"] == row["sham"]
        groups[policy] = dict(measures)
    assert groups["suffix-only"]["joint_before_after"] == 0
    discordant_permutation = sum(p["full-ordered"] != p["full-permuted"] for p in pairwise.values())
    write_json(output, {
        "protocol": PROTOCOL, "pairs": len(labels), "gpu": result["device"], "model": result["model"],
        "manifest_sha256": digest(manifest), "private_predictions_sha256": digest(raw),
        "groups": groups, "pair_success_permutation_discordance": discordant_permutation,
        "p95_batch_seconds": sorted(x["wall_seconds"] for x in result["batches"])[int(.95*len(result["batches"]))],
        "input_tokens_max": max(x["input_tokens"] for x in receipts), "development_only": True,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("freeze", "run", "summary"))
    ap.add_argument("work", type=Path)
    for flags in ("inputs", "feasibility", "model", "oracle", "output"):
        ap.add_argument(f"--{flags}", type=Path)
    ap.add_argument("--archives", nargs=3, type=Path)
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()
    if args.phase == "freeze":
        freeze(args.work, args.inputs, args.feasibility, args.archives)
    elif args.phase == "run":
        run(args.work, args.model, args.batch)
    else:
        summarize(args.work, args.oracle, args.output)
