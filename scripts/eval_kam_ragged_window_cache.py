#!/usr/bin/env python3
"""Validate greedy output fidelity and execution time on fixed ragged QASPER batches."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, stable
from diagnose_kam_window_cache import BATCH, DECODE_CAP, SEEDS, trace
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import NATIVE, keyed, read


PROTOCOL = "kam-qasper-ragged-window-cache-v1"
ARMS = ("uncached","cached")


def freeze(manifest, output):
    spec = read(manifest)
    cases = spec["cases"]["test"]
    selected = []
    for band, count in (((2048,4096),16),((4096,8192-DECODE_CAP),16)):
        low, high = band
        pool = [r for r in cases if low < r["input_tokens"] <= high]
        native = sorted((r for r in pool if r["cohort"] == NATIVE),key=lambda r:stable(PROTOCOL+r["paper_id"]))
        supported = sorted((r for r in pool if r["cohort"] != NATIVE),key=lambda r:stable(PROTOCOL+r["paper_id"]))
        choices = native[:8] + supported[:count-min(8,len(native))]
        assert len(choices) == count
        selected.extend(sorted(choices,key=lambda r:(r["input_tokens"],r["question_id"])))
    assert len({r["paper_id"] for r in selected}) == len(selected) == 32
    assert all(len({r["input_tokens"] for r in selected[i:i+BATCH]}) > 1 for i in range(0,len(selected),BATCH))
    write_json(output,{"protocol":PROTOCOL,"qas_manifest_sha256":digest(manifest),
        "test_packet_sha256":spec["files_sha256"]["test"],"seeds":SEEDS,
        "cases":[{k:r[k] for k in ("paper_id","question_id","cohort","input_tokens","input_sha256")} for r in selected]})


def run(work, qasper, root, source, checkpoints, seed):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import RaggedCachedAdapters, RaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer
    from prepare_kam_qasper_open_answer import measure, publisher_grader

    manifest = work/"ragged-cache-manifest.json"
    spec = read(manifest)
    original = qasper/"manifest.json"
    fixture = qasper/"test.json"
    assert spec["protocol"] == PROTOCOL and spec["qas_manifest_sha256"] == digest(original)
    assert spec["test_packet_sha256"] == digest(fixture) and torch.cuda.get_device_name() == GPU
    raw = {r["question_id"]:r for r in read(fixture)}
    selected = []
    for case in spec["cases"]:
        row = raw[case["question_id"]]
        assert case == {k:row[k] for k in case}
        assert len(row["ids"]) == case["input_tokens"] and keyed(row["ids"]) == case["input_sha256"]
        selected.append(row)
    grade,grade_hash = publisher_grader(qasper/"qasper-test-and-evaluator-v0.3.tgz")
    assert grade_hash == read(original)["grader_sha256"]
    _,model,stack,_,receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
    assert receipt["adapter_sha256"] == read(qasper/"choice.json")["adapter_sha256"][str(seed)]
    tokenizer, token_file = load_locked_tokenizer(root)
    assert digest(token_file) == read(original)["source_inputs"]["tokenizer_sha256"]
    stack.context(None,False)
    eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
    reference, cache = RaggedAttention(model), RaggedWindowCache(model)
    reference.mode = "tail-32"
    batches, warmed = [], set()
    with torch.inference_mode(),mixed_precision():
        for start in range(0,len(selected),BATCH):
            rows = selected[start:start+BATCH]
            data, indices, cursor, lengths = batch_tokens(reference,rows)
            width = data.size(1)
            adapters = RaggedCachedAdapters(stack,width)

            def full(tokens, ix, positions, offset):
                return project(model,tokens,ix,positions)

            def incremental(tokens, ix, positions, offset):
                if not offset:
                    cache.reset(reference.plan,data.device)
                    adapters.reset()
                    return project(model,tokens,ix,positions)
                cache.advance(positions,tuple(n+offset for n in lengths))
                adapters.advance(positions,ix)
                hidden = model.model(input_ids=tokens[ix,positions][:,None],position_ids=positions[:,None],
                                     use_cache=False).last_hidden_state[:,0]
                return unembed(model,hidden)

            if width not in warmed:
                with reference.installed():
                    full(data,indices,cursor-1,0)
                with cache.installed(),adapters.installed():
                    for offset in range(DECODE_CAP):
                        incremental(data,indices,cursor+offset-1,offset)
                cache.cache.clear()
                adapters.cache.clear()
                warmed.add(width)
            order = ARMS if (start//BATCH+SEEDS.index(seed))%2 == 0 else ARMS[::-1]
            captured = {}
            for arm in order:
                if arm == "cached":
                    with cache.installed(),adapters.installed():
                        captured[arm] = trace(incremental,data,indices,cursor,eos,record_history=False)
                    cache.cache.clear()
                    adapters.cache.clear()
                else:
                    with reference.installed():
                        captured[arm] = trace(full,data,indices,cursor,eos,record_history=False)
            a,b = (captured[x] for x in ARMS)
            batch = {"ids":[r["question_id"] for r in rows],"lengths":lengths,"width":width,"order":order,
                "first_logits_exact":torch.equal(a["first_logits"],b["first_logits"]),
                "exact_outputs":((a["ids"]==b["ids"]).all(dim=-1) & (a["counts"]==b["counts"])).tolist(),
                "arms":{}}
            for arm, result in captured.items():
                answers = [measure(grade,tokenizer.decode(ids[:n],skip_special_tokens=True),r["gold"])
                           for ids,n,r in zip(result["ids"].tolist(),result["counts"].tolist(),rows,strict=True)]
                batch["arms"][arm] = {k:result[k] for k in ("first_seconds","generation_seconds","peak_bytes")} | {"answers":answers}
            batches.append(batch)
    write_json(work/f"ragged-cache-{seed}.json",{"protocol":PROTOCOL,"gpu":GPU,"seed":seed,"manifest_sha256":digest(manifest),
        "adapter_sha256":receipt["adapter_sha256"],"batches":batches})


def summarize(work):
    manifest = work/"ragged-cache-manifest.json"
    spec = read(manifest)
    expected = [r["question_id"] for r in spec["cases"]]
    cutoff = read(work/"qasper-choice.json")
    receipts, hashes = [], {}
    for seed in SEEDS:
        p = work/f"ragged-cache-{seed}.json"
        row = read(p)
        assert (row["protocol"],row["seed"],row["manifest_sha256"]) == (PROTOCOL,seed,digest(manifest))
        assert row["adapter_sha256"] == cutoff["adapter_sha256"][str(seed)]
        assert [k for b in row["batches"] for k in b["ids"]] == expected
        receipts.append(row["batches"])
        hashes[p.stem] = digest(p)
    counts = len(SEEDS)*len(expected)
    exact = sum(sum(b["exact_outputs"]) for packet in receipts for b in packet)
    first = all(b["first_logits_exact"] for packet in receipts for b in packet)
    latency = {arm:{key:np.array([[b["arms"][arm][key] for b in packet] for packet in receipts])
                    for key in ("first_seconds","generation_seconds","peak_bytes")} for arm in ARMS}
    observed = 1-latency["cached"]["generation_seconds"]/latency["uncached"]["generation_seconds"]
    draws = np.random.default_rng(731997).integers(observed.shape[1],size=(10000,observed.shape[1]))
    saving = float(np.median(observed))
    native = np.array([r["cohort"] == NATIVE for r in spec["cases"]])
    quality = {}
    for arm in ARMS:
        rows = [[r for b in p for r in b["arms"][arm]["answers"]] for p in receipts]
        quality[arm] = {key:float(np.array([[r[key] for r in p] for p in rows])[:,keep].mean()) for key,keep in (
            ("answer_f1",~native),("answer_em",~native),("abstained",native))}
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"presentations":counts,"exact_output_count":exact,"first_logits_exact":first,
            "paired_median_completion_fraction_saved":saving,"batch_bootstrap95_given_seeds":np.quantile(
                np.median(observed[:,draws],axis=(0,2)),(.025,.975)).tolist(),
            "passes":exact == counts and first and saving >= .25,"quality":quality,"telemetry":{
                arm:{key:dict(zip(("p50","p95"),np.quantile(v,(.5,.95)).tolist(),strict=True)) for key,v in t.items()}
                for arm,t in latency.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action",required=True)
    for action,fields in (("freeze",("manifest","output")),("run",("work","qasper","root","source","checkpoints")),
                          ("summary",("work","output"))):
        c = actions.add_parser(action)
        for name in fields:
            c.add_argument(name,type=Path)
        if action == "run":
            c.add_argument("seed",type=int,choices=SEEDS)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.manifest,a.output)
    elif a.action == "run":
        run(a.work,a.qasper,a.root,a.source,a.checkpoints,a.seed)
    else:
        write_json(a.output,summarize(a.work))
