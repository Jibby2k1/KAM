#!/usr/bin/env python3
"""Evaluate complete LongBench v2 at a common eight-thousand-token cap."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_longbench_multifield import document_ci
from eval_kam_scifact_verification import RUNS
from eval_kam_wikitext_full import DEVICE
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-longbench-v2-eight-k-matched-v1"
PUBLISHER_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
PUBLISHER_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
LETTERS = "ABCD"
ORDERS = tuple(tuple((slot + shift) % 4 for slot in range(4)) for shift in range(4))
MODES = ("capped-context", "question-only")
CAP = 8192
TOKEN_BUDGET = 16384
CASES = 503


def context_slice(ids, budget, omission):
    if len(ids) <= budget:
        return ids
    free = budget - len(omission)
    assert free >= 2
    first = free // 2
    last = free - first
    return [*ids[:first], *omission, *ids[-last:]]


def freeze(work, model_root, checkpoint_lock):
    from prepare_kam_long_sparse import load_locked_tokenizer

    publisher = work / "publisher-data.json"
    assert digest(publisher) == PUBLISHER_SHA256
    with publisher.open() as stream:
        source = json.load(stream)
    assert len(source) == len({r["_id"] for r in source}) == CASES
    codec, tokenizer_file = load_locked_tokenizer(model_root)
    pinned = read(checkpoint_lock)
    assert pinned["tokenizer_sha256"] == digest(tokenizer_file)

    def encode(s):
        return codec.encode(s, add_special_tokens=False, verbose=False)

    sep = "KAM_SOURCE_INSERTION"
    header = ("Use the source when it is available to select the answer to the question. "
              "Respond with just A, B, C, or D.\n\n<source>\n")
    template = lambda s: codec.apply_chat_template([{"role": "user", "content": s}], tokenize=False,
                                                  add_generation_prompt=True)
    prefix_text = template(header + sep).split(sep)[0]
    prefix = encode(prefix_text)
    omission = encode("\n\n[... middle of source omitted ...]\n\n")
    withheld = encode("[source withheld]")
    records, material = [], []
    for row in source:
        ident = row["_id"]
        options = [row[f"choice_{letter}"] for letter in LETTERS]
        assert len(row["answer"]) == 1 and row["answer"] in LETTERS
        distinct_options = len({x.strip() for x in options})
        tails = []
        for order in ORDERS:
            choices = "\n".join(f"{slot}. {options[ii]}" for slot, ii in zip(LETTERS, order, strict=True))
            text = template(header + sep + f"\n</source>\n\nQuestion: {row['question']}\n\n{choices}\n\nChoice:")
            start, end = text.split(sep, maxsplit=1)
            assert start == prefix_text
            tails.append(encode(end))
        text = row["context"]
        document = encode(text)
        allowed = CAP - len(prefix) - max(map(len, tails))
        shortened = context_slice(document, allowed, omission)
        entry = {"id": ident, "source_tokens": shortened, "tails": tails}
        kept = len(shortened) - (len(omission) if len(document) > allowed else 0)
        records.append({"id": ident, "label": LETTERS.index(row["answer"]), "domain": row["domain"],
                        "subdomain": row["sub_domain"], "difficulty": row["difficulty"],
                        "length": row["length"], "source_sha256": stable(text), "distinct_options": distinct_options,
                        "full_tokens": len(document), "kept_tokens": kept, "digest": keyed(entry)})
        material.append(entry)
        if len(records) % 100 == 0:
            print(f"encoded {len(records)} documents", flush=True)
    assert len({r["domain"] for r in records}) == 6 and all(r["kept_tokens"] > 0 for r in records)
    payload = work / "longbench-v2-material.json"
    write_json(payload, {"prefix": prefix, "withheld": withheld, "cases": material})
    write_json(work / "longbench-v2-manifest.json",
               {"protocol": PROTOCOL, "publisher_revision": PUBLISHER_REVISION, "publisher_sha256": PUBLISHER_SHA256,
                "tokenizer_sha256": digest(tokenizer_file), "parent_checkpoint_lock_sha256": digest(checkpoint_lock),
                "model": pinned["model"], "checkpoint_lock": pinned["checkpoint_lock"], "cap": CAP, "orders": ORDERS,
                "inputs_sha256": digest(payload), "records": records})


def batches(plan):
    plan.sort(key=lambda r: (-len(r[-1]), r[0], r[1]))
    start = 0
    while start < len(plan):
        width = len(plan[start][-1])
        size = min(64, TOKEN_BUDGET // width)
        assert size > 0
        yield plan[start:start+size]
        start += size


def score(work, model_root, index, pilot):
    import torch

    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits, pad
    from kam_adapter_preservation import model_identity

    assert torch.cuda.get_device_name() == DEVICE
    manifest = work / "longbench-v2-manifest.json"
    payload = work / "longbench-v2-material.json"
    spec = read(manifest)
    assert spec["protocol"] == PROTOCOL and spec["publisher_sha256"] == PUBLISHER_SHA256
    assert spec["model"] == list(model_identity(model_root)[:2])
    assert spec["orders"] == list(map(list, ORDERS)) and spec["cap"] == CAP
    assert spec["tokenizer_sha256"] == digest(model_root / "model" / "tokenizer.json")
    assert spec["inputs_sha256"] == digest(payload)
    material = read(payload)
    seed, recipe, arm = RUNS[index]
    model, codec, stack, load = load_checkpoint(model_root, seed, recipe, arm)
    digest_lock = spec["checkpoint_lock"].get(f"{seed}-{arm}")
    pin = digest_lock["checkpoint_sha256"] if digest_lock else None
    assert load["adapter_sha256"] == pin
    letters = [codec.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(ids) == 1 for ids in letters) and len({ids[0] for ids in letters}) == 4
    assert model.lm_head.bias is None
    basis = model.lm_head.weight.index_select(0, torch.tensor([ids[0] for ids in letters], device="cuda"))
    identity = {"protocol": PROTOCOL, "manifest_sha256": digest(manifest), "gpu": DEVICE,
                "torch": str(torch.__version__), "source_sha256": digest(Path(__file__))}
    pilot_path = work / "longbench-v2-pilot.json"
    if not pilot:
        previous = read(pilot_path)
        assert previous["identity"] == identity and previous["gate"] is True
    items = tuple(zip(spec["records"], material["cases"], strict=True))
    if pilot:
        items = items[:3]
    outcomes, timings = [], {}
    for mode in MODES:
        plan = []
        for idx, (case, entry) in enumerate(items):
            assert entry["id"] == case["id"] and keyed(entry) == case["digest"]
            source = entry["source_tokens"] if mode == "capped-context" else material["withheld"]
            for rotation, tail in enumerate(entry["tails"]):
                prompt = [*material["prefix"], *source, *tail]
                assert len(prompt) <= CAP
                plan.append((idx, rotation, prompt))
        outputs = np.full((len(items), 4, 4), np.nan)
        times = []
        torch.cuda.reset_peak_memory_stats()
        for step, group in enumerate(batches(plan)):
            ids, mask = pad([r[-1] for r in group], codec.pad_token_id)
            assert ids.numel() <= TOKEN_BUDGET
            if step == 0:
                next_logits(model, stack, ids, mask, projection=basis)
            torch.cuda.synchronize()
            begin = perf_counter()
            values = next_logits(model, stack, ids, mask, projection=basis)[0].tolist()
            times.append({"seconds": perf_counter() - begin, "rows": len(group), "padded_tokens": ids.numel(),
                          "source_and_prompt_tokens": sum(len(r[-1]) for r in group)})
            for (idx, rotation, _), value in zip(group, values, strict=True):
                outputs[idx, rotation, list(ORDERS[rotation])] = value
        assert np.isfinite(outputs).all()
        timings[mode] = {"batches": times, "peak_bytes": torch.cuda.max_memory_allocated()}
        outcomes.append(outputs.tolist())
    if pilot:
        write_json(pilot_path, {"identity": identity, "gate": True, "tested_shapes": len(items) * 4 * len(MODES),
                                "timings": timings})
        return
    write_json(work / f"longbench-v2-reader-{index}.json",
               {"identity": identity, "pilot_sha256": digest(pilot_path), "index": index,
                "checkpoint_sha256": load["adapter_sha256"], "seed": seed, "recipe": recipe, "arm": arm,
                "case_ids": [case["id"] for case, _ in items], "scores": dict(zip(MODES, outcomes, strict=True)),
                "timings": timings})


def statistics(x, truth):
    logits = x.mean(axis=2)
    maxima = logits == logits.max(axis=-1, keepdims=True)
    correct = (logits.argmax(axis=-1) == truth) & (maxima.sum(axis=-1) == 1)
    single = (x.argmax(axis=-1) == truth[None, :, None]) & ((x == x.max(axis=-1, keepdims=True)).sum(axis=-1) == 1)
    nll = np.logaddexp.reduce(logits, axis=-1) - logits[:, np.arange(len(truth)), truth]
    return {"pooled_accuracy": float(correct.mean()), "pooled_accuracy_by_seed": correct.mean(axis=1).tolist(),
            "original_accuracy": float(single[:, :, 0].mean()), "strict_accuracy": float(single.all(axis=-1).mean()),
            "nll": float(nll.mean()), "ties": int((maxima.sum(axis=-1) != 1).sum())}, correct


def summarize(work, output):
    manifest = work / "longbench-v2-manifest.json"
    pilot = work / "longbench-v2-pilot.json"
    spec, ready = read(manifest), read(pilot)
    assert ready["gate"] and ready["identity"]["manifest_sha256"] == digest(manifest)
    assert ready["identity"]["source_sha256"] == digest(Path(__file__))
    rows = spec["records"]
    groups = np.array([r["source_sha256"] for r in rows])
    unique_options = np.array([r["distinct_options"] == 4 for r in rows])
    truth = np.array([r["label"] for r in rows])
    raw_hashes = {path.stem: digest(path) for path in (manifest, pilot)}
    values, profiles = defaultdict(list), defaultdict(list)
    for index, (seed, recipe, arm) in enumerate(RUNS):
        path = work / f"longbench-v2-reader-{index}.json"
        result = read(path)
        assert result["identity"] == ready["identity"] and result["pilot_sha256"] == digest(pilot)
        assert (result["index"], result["seed"], result["recipe"], result["arm"]) == (index, seed, recipe, arm)
        assert result["case_ids"] == [r["id"] for r in rows]
        expected = spec["checkpoint_lock"].get(f"{seed}-{arm}")
        assert result["checkpoint_sha256"] == (expected["checkpoint_sha256"] if expected else None)
        for mode in MODES:
            matrix = np.array(result["scores"][mode])
            assert matrix.shape == (CASES, 4, 4) and np.isfinite(matrix).all()
            values[mode, arm].append(matrix)
            timing = result["timings"][mode]
            history = timing["batches"]
            assert sum(x["rows"] for x in history) == 4 * CASES
            profiles[mode, arm].append({"median_batch_ms": 1000 * median(x["seconds"] for x in history),
                                        "presentations_per_second": 4 * CASES / sum(x["seconds"] for x in history),
                                        "peak_bytes": timing["peak_bytes"]})
        raw_hashes[path.stem] = digest(path)
    modes, accuracy = {}, {}
    for mode in MODES:
        modes[mode] = {}
        for arm in ("pretrained", "kam", "dot"):
            x = np.stack(values[mode, arm])
            stats, accuracy[mode, arm] = statistics(x, truth)
            cells = {}
            for field in ("domain", "difficulty", "length"):
                rows_as_category = np.array([r[field] for r in rows])
                cells[field] = {}
                for category in sorted(set(rows_as_category)):
                    keep = rows_as_category == category
                    cells[field][category] = {"n": int(keep.sum()), **statistics(x[:, keep], truth[keep])[0]}
            modes[mode][arm] = {**stats, "strata": cells, "profiles": profiles[mode, arm],
                                "unique_options": statistics(x[:, unique_options], truth[unique_options])[0]}
    effect = accuracy[MODES[0], "kam"].astype(float) - accuracy[MODES[0], "dot"]
    comparison = document_ci(effect, groups)
    gate = comparison["mean"] >= .02 and comparison["ci95_document"][0] > 0 and sum(
        value > 0 for value in comparison["by_seed"]) >= 2
    context_lift = {arm: document_ci(accuracy[MODES[0], arm].astype(float) - accuracy[MODES[1], arm], groups)
                    for arm in ("pretrained", "kam", "dot")}
    write_json(output, {"protocol": PROTOCOL, "cohort": CASES, "raw_sha256": raw_hashes,
                        "source_groups": len(set(groups)), "unique_options_cases": int(unique_options.sum()),
                        "modes": modes, "paired_kam_minus_dot": comparison,
                        "distinct_option_kam_minus_dot": document_ci(effect[:, unique_options], groups[unique_options]),
                        "context_lift": context_lift, "promotion_gate": gate,
                        "complete_sources": sum(r["full_tokens"] == r["kept_tokens"] for r in rows),
                        "median_fraction_retained": median(r["kept_tokens"] / r["full_tokens"] for r in rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for mode, fields in (("freeze", ("work", "model", "pins")), ("summary", ("work", "output"))):
        command = commands.add_parser(mode)
        for field in fields:
            command.add_argument(field, type=Path)
    command = commands.add_parser("score")
    command.add_argument("work", type=Path)
    command.add_argument("model", type=Path)
    command.add_argument("index", type=int, choices=range(len(RUNS)))
    command.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.work, args.model, args.pins)
    elif args.stage == "score":
        score(args.work, args.model, args.index, args.pilot)
    else:
        summarize(args.work, args.output)
