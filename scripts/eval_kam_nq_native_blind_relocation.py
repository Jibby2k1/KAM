#!/usr/bin/env python3
"""Evaluate a fixed question-only move on supported and native-null NQ articles."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter
from types import ModuleType

import numpy as np

from analyze_kam_nq_lexical_localization import locate
from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import normalize, prompt, span_in
from eval_kam_nq_blind_relocation import ARMS, move_tail
from eval_kam_squad_answerability_transfer import GRADER_SHA, article_ci, reader_metrics
from kam_math_kl_protocol import write_json
from prepare_kam_natural_router import title_key
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, intervals, keyed, read

PROTOCOL = "kam-nq-native-blind-relocation-v1"
LABELS = ("supported", "unanswerable")
WIDTH = 512
PAIR_SHARDS = 8


def recover_geometry(tokenizer, row):
    text = tokenizer.decode(row["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    _, article_and_question = text.split("\n\nArticle:\n", 1)
    article, question_and_suffix = article_and_question.rsplit("\n\nQuestion: ", 1)
    question = question_and_suffix.split("<|eot_id|>", 1)[0]
    title, body = article.split("\n\n", 1)
    assert stable(normalize(question)) == row["question_sha256"] and stable(title_key(title)) == row["title_sha256"]
    assert prompt(tokenizer, article, question) == text
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    assert encoded["input_ids"] == row["ids"] and keyed(row["ids"]) == row["input_sha256"]
    start = text.index(article)
    left, right = intervals(encoded["offset_mapping"], start, [(len(article)-len(body), len(article))],
                            len(article))[0]
    assert right-left >= WIDTH
    return question, (left, right)


def freeze(native_man, native_raw, blind_man, idf, model, work):
    from prepare_kam_long_sparse import load_locked_tokenizer

    spec, earlier, idf_spec = read(native_man), read(blind_man), read(idf)
    assert spec["protocol"] == "kam-nq-native-abstention-later-capacity-v1" and spec["split"] == "test"
    assert earlier["protocol"] == "kam-nq-independent-blind-relocation-v1" and earlier["width"] == WIDTH
    assert earlier["idf_sha256"] == digest(idf) and spec["raw_sha256"] == digest(native_raw)
    assert idf_spec["calibration_sha256"] == earlier["reserved_sha256"]["calibration"]
    tokenizer, token_file = load_locked_tokenizer(model)
    assert digest(token_file) == earlier["tokenizer_sha256"]
    locked, material = [], []
    for pair, raw in zip(spec["pairs"], read(native_raw), strict=True):
        if pair["supported"]["input_tokens"] <= 2048:
            continue
        matched = {}
        for label in LABELS:
            record, source = pair[label], raw[label]
            assert record == {k: source[k] for k in record}
            assert bool(source["answers"]) == (label == "supported")
            assert len(source["ids"]) == source["input_tokens"] and source["input_tokens"] > 2048
            question, body = recover_geometry(tokenizer, source)
            matched[label] = source | {"question": question, "body": body}
        locked.append(pair)
        material.append(matched)
    assert len(locked) == 64
    for key in ("id", "title_sha256", "input_sha256", "question_sha256"):
        used = {row[key] for row in earlier["cases"]}
        fresh = {p[label][key] for p in locked for label in LABELS}
        assert len(fresh) == 128 and fresh.isdisjoint(used)
    path = work/"nq-native-layout-cases.json"
    write_json(path, material)
    write_json(work/"nq-native-layout-manifest.json", {"protocol": PROTOCOL, "arms": ARMS, "width": WIDTH,
        "pairs": locked, "seeds": SEEDS, "batch": BATCH, "shards": PAIR_SHARDS,
        "native_manifest_sha256": digest(native_man), "earlier_blind_manifest_sha256": digest(blind_man),
        "idf_sha256": digest(idf), "tokenizer_sha256": digest(token_file), "fixture_sha256": digest(path)})


def run(work, root, source, checkpoints, seed, shard):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate
    from eval_kam_qasper_sufficiency import audit_prompt, projection
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest, fixture = (work/name for name in ("nq-native-layout-manifest.json", "nq-native-layout-cases.json"))
    spec, rows = read(manifest), read(fixture)
    assert spec["protocol"] == PROTOCOL and spec["fixture_sha256"] == digest(fixture)
    assert torch.cuda.get_device_name() == GPU and 0 <= shard < PAIR_SHARDS
    assert len(rows) == len(spec["pairs"]) and len(rows) % PAIR_SHARDS == 0
    n = len(rows)//PAIR_SHARDS
    first, last = shard*n, (shard+1)*n
    selected = []
    for pair, expected in zip(rows[first:last], spec["pairs"][first:last], strict=True):
        for label in LABELS:
            row, fixed = pair[label], expected[label]
            assert fixed == {k: row[k] for k in fixed} and keyed(row["ids"]) == fixed["input_sha256"]
            assert stable(normalize(row["question"])) == fixed["question_sha256"]
            selected.append(row | {"label": label})
    idf_file = work/"nq-blind-idf.json"
    assert spec["idf_sha256"] == digest(idf_file)
    idf = read(idf_file)
    freq = Counter(idf["frequency"])
    tokenizer, tok = load_locked_tokenizer(root)
    assert spec["tokenizer_sha256"] == digest(tok)
    grader = work/"evaluate-v2.0.py"
    assert digest(grader) == GRADER_SHA
    scoring = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(), grader.name, "exec"), scoring.__dict__)
    record, telemetry = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    localization, audits, warm = {}, {}, set()
    with torch.inference_mode():
        _, model, stack, _, model_id = load_trained(root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert model_id["adapter_sha256"] == read(work/"qasper-choice.json")["adapter_sha256"][str(seed)]
        stack.context(None, False)
        attention = RaggedAttention(model)
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
        projection_matrix = projection(model.config.hidden_size)
        with attention.installed():
            for at in range(0, len(selected), BATCH):
                batch = selected[at:at+BATCH]
                layouts = {arm: [] for arm in ARMS}
                elapsed = 0.
                for row in batch:
                    original, body, question = row["ids"], row["body"], row["question"]
                    begin = perf_counter()
                    ranges, texts, index, _ = locate(tokenizer, original, body, question, idf["total"], freq, WIDTH)
                    chosen = move_tail(original, body, ranges[index])
                    elapsed += perf_counter()-begin
                    choice = int(stable("kam-nq-independent-blind-relocation-v1:uniform:"+row["id"]), 16) % len(ranges)
                    uniform = move_tail(original, body, ranges[choice])
                    for view in (chosen, uniform):
                        assert len(view) == len(original) and Counter(view) == Counter(original)
                        assert view[:body[0]] == original[:body[0]] and view[body[1]:] == original[body[1]:]
                    for arm, ids in zip(ARMS, (original, chosen, uniform, original), strict=True):
                        layouts[arm].append({"ids": ids})
                    localization[row["id"]] = {arm: {"range": ranges[position], "alias": any(
                            span_in(alias, normalize(texts[position])) for alias in row["answers"])}
                        for arm, position in (("bm25-32", index), ("uniform-32", choice))}
                offset = (first*2//BATCH+at//BATCH+SEEDS.index(seed)) % len(ARMS)
                for arm in ARMS[offset:]+ARMS[:offset]:
                    attention.mode = "flash" if arm == "original-flash" else "tail-32"
                    data, indices, cursor, lengths = batch_tokens(attention, layouts[arm])
                    key = f"{attention.mode}-{data.size(1)}"
                    if key not in warm:
                        audits[key] = audit_prompt(model, data, indices, cursor, lengths, projection_matrix)
                        warm.add(key)
                    ids, counts, _, stats = generate(model, data, indices, cursor, eos)
                    extra = elapsed if arm == "bm25-32" else 0.
                    telemetry[arm].append(stats | {"route_seconds": extra})
                    for row, tokens, count in zip(batch, ids, counts, strict=True):
                        answer = tokenizer.decode(tokens[:count], skip_special_tokens=True)
                        record[arm].append({"id": row["id"], "label": row["label"],
                                            **reader_metrics(scoring, answer, row["answers"])})
    write_json(work/f"nq-native-layout-{seed}-{shard}.json", {"protocol": PROTOCOL, "seed": seed, "shard": shard,
        "source_sha256": digest(Path(__file__)), "gpu": GPU, "manifest_sha256": digest(manifest),
        "adapter_sha256": model_id["adapter_sha256"], "grader_sha256": digest(grader), "audits": audits,
        "outcomes": record, "telemetry": telemetry, "localization": localization})


def summarize(work):
    path = work/"nq-native-layout-manifest.json"
    spec, lock = read(path), read(work/"qasper-choice.json")
    assert spec["protocol"] == PROTOCOL and tuple(spec["arms"]) == ARMS
    cases = spec["pairs"]
    n = len(cases)//PAIR_SHARDS
    receipts, hashes = {}, {}
    for seed, shard in product(SEEDS, range(PAIR_SHARDS)):
        src = work/f"nq-native-layout-{seed}-{shard}.json"
        packet = read(src)
        assert (packet["protocol"], packet["seed"], packet["shard"]) == (PROTOCOL, seed, shard)
        assert packet["manifest_sha256"] == digest(path) and packet["grader_sha256"] == GRADER_SHA
        assert packet["adapter_sha256"] == lock["adapter_sha256"][str(seed)]
        ids = [p[label]["id"] for p in cases[n*shard:n*(shard+1)] for label in LABELS]
        assert set(packet["localization"]) == set(ids)
        for arm in ARMS:
            assert [r["id"] for r in packet["outcomes"][arm]] == ids
            assert len(packet["telemetry"][arm])*BATCH == len(ids)
        if seed != SEEDS[0]:
            assert packet["localization"] == receipts[SEEDS[0], shard]["localization"]
        receipts[seed, shard] = packet
        hashes[src.stem] = digest(src)
    pairs = np.array([r["supported"]["title_sha256"] for r in cases])
    assert len(set(pairs)) == len(cases)
    per_label = {"F1": ("f1", "supported"), "EM": ("em", "supported"), "native_abstention": ("abstained", "unanswerable"),
                 "false_abstention": ("abstained", "supported")}
    values, summary = {}, {}
    for arm in ARMS:
        collected = [[r for shard in range(PAIR_SHARDS) for r in receipts[seed,shard]["outcomes"][arm]] for seed in SEEDS]
        values[arm] = {k: np.array([[row[metric] for row in seq if row["label"] == label] for seq in collected],dtype=float)
                       for k,(metric,label) in per_label.items()}
        summary[arm] = {key: article_ci(v, pairs) for key, v in values[arm].items()}
        timing = [r for packet in receipts.values() for r in packet["telemetry"][arm]]
        summary[arm]["latency"] = {k: np.quantile([x[k]+x["route_seconds"] for x in timing],(.5,.95)).tolist()
                                   for k in ("first_seconds", "generation_seconds")}
        summary[arm]["median_route_seconds"] = float(np.median([t["route_seconds"] for t in timing]))
    contrasts = {arm: {key: article_ci(v-values[arm][key],pairs) for key,v in values["bm25-32"].items()}
                 for arm in ARMS if arm != "bm25-32"}
    primary = contrasts["original-32"]
    f1, native = primary["F1"], primary["native_abstention"]
    return {"protocol": PROTOCOL, "manifest_sha256": digest(path), "raw_sha256": hashes,
        "source_hashes": sorted({p["source_sha256"] for p in receipts.values()}), "pairs": len(cases),
        "modes": summary, "bm25_minus": contrasts,
        "passes_supported_f1": f1["article_mean"] >= .05 and f1["article_bootstrap95_given_seeds"][0] > 0,
        "passes_native_guardrail": native["article_mean"] >= -.02 and native["article_bootstrap95_given_seeds"][0] >= -.05}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    commands = (("freeze", ("native_manifest", "native_raw", "blind_manifest", "idf", "model", "work")),
                ("run", ("work", "root", "source", "checkpoints")), ("summary", ("work", "output")))
    for action, names in commands:
        command = sub.add_parser(action)
        for name in names:
            command.add_argument(name, type=Path)
        if action == "run":
            command.add_argument("--seed", type=int, choices=SEEDS, required=True)
            command.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.native_manifest, args.native_raw, args.blind_manifest, args.idf, args.model, args.work)
    elif args.action == "run":
        run(args.work, args.root, args.source, args.checkpoints, args.seed, args.shard)
    else:
        write_json(args.output, summarize(args.work))
