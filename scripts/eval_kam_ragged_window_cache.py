#!/usr/bin/env python3
"""Validate greedy output fidelity and execution time on fixed ragged QASPER batches."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, stable
from diagnose_kam_window_cache import BATCH, DECODE_CAP, SEEDS, trace
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import NATIVE, keyed, read


PROTOCOL = "kam-qasper-ragged-window-cache-v1"
ARMS = ("uncached","cached")
PORTABLE_PROTOCOL = "kam-l4-qasper-static-ragged-window-cache-v1"
PORTABLE_ARMS = (*ARMS,"static")
L4 = "NVIDIA L4"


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


def replay_fidelity(full, incremental, reference, caches, adapters, data, indices, cursor, eos):
    import torch

    with reference.installed():
        base = trace(full,data,indices,cursor,eos)
    tests = {}
    for arm,cache in caches.items():
        with cache.installed(),adapters.installed():
            tests[arm] = trace(partial(incremental,cache),data,indices,cursor,eos,teacher=base["history"])
        cache.cache.clear()
        adapters.cache.clear()
    steps = []
    for offset,(reference,mask) in enumerate(zip(base["history"],base["masks"],strict=True)):
        gathered, static = (tests[name]["history"][offset] for name in ("cached","static"))
        lead = reference.topk(2,dim=-1).values.diff(dim=-1).abs()[:,0]
        predicted = static.topk(2,dim=-1).values.diff(dim=-1).abs()[:,0]
        df = static-reference
        error_range = df.amax(dim=-1)-df.amin(dim=-1)
        match = static.argmax(dim=-1) == reference.argmax(dim=-1)
        assert not ((lead > error_range) & ~match & mask).any()
        steps.append({"offset":offset,"active":mask.tolist(),"top_one_matches":match.tolist(),
            "uncached_margin":lead.tolist(),"static_margin":predicted.tolist(),"error_range":error_range.tolist(),
            "exact_static_gathered_logits":torch.eq(gathered,static).all(dim=-1).tolist(),
            "static_gathered_max_abs_delta":(gathered-static).abs().amax(dim=-1).tolist()})
    return steps


def run(work, qasper, root, source, checkpoints, seed, static_l4=False, audit_batch=None):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import RaggedCachedAdapters, RaggedWindowCache, StaticRaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer
    from prepare_kam_qasper_open_answer import measure, publisher_grader

    manifest = work/"ragged-cache-manifest.json"
    spec = read(manifest)
    original = qasper/"manifest.json"
    fixture = qasper/"test.json"
    protocol = PORTABLE_PROTOCOL if static_l4 else PROTOCOL
    device = L4 if static_l4 else GPU
    assert spec["protocol"] == PROTOCOL and spec["qas_manifest_sha256"] == digest(original)
    assert spec["test_packet_sha256"] == digest(fixture) and torch.cuda.get_device_name() == device
    raw = {r["question_id"]:r for r in read(fixture)}
    selected = []
    for case in spec["cases"]:
        row = raw[case["question_id"]]
        assert case == {k:row[k] for k in case}
        assert len(row["ids"]) == case["input_tokens"] and keyed(row["ids"]) == case["input_sha256"]
        selected.append(row)
    grade,grade_hash = publisher_grader(qasper/"qasper-test-and-evaluator-v0.3.tgz")
    assert grade_hash == read(original)["grader_sha256"]
    _,model,stack,_,receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")),expected_device=device)
    assert receipt["adapter_sha256"] == read(qasper/"choice.json")["adapter_sha256"][str(seed)]
    tokenizer, token_file = load_locked_tokenizer(root)
    assert digest(token_file) == read(original)["source_inputs"]["tokenizer_sha256"]
    stack.context(None,False)
    eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
    reference, caches = RaggedAttention(model), {"cached":RaggedWindowCache(model)}
    arms = ARMS
    if static_l4:
        selected = selected[:16]
        assert all(row["input_tokens"] <= 4096 for row in selected)
        caches["static"] = StaticRaggedWindowCache(model)
        arms = PORTABLE_ARMS
    if audit_batch is not None:
        assert static_l4 and 0 <= audit_batch < len(selected)//BATCH
        selected = selected[audit_batch*BATCH:(audit_batch+1)*BATCH]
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

            def incremental(cache, tokens, ix, positions, offset):
                if not offset:
                    cache.reset(reference.plan,data.device)
                    adapters.reset()
                    return project(model,tokens,ix,positions)
                cache.advance(positions,tuple(n+offset for n in lengths))
                adapters.advance(positions,ix)
                hidden = model.model(input_ids=tokens[ix,positions][:,None],position_ids=positions[:,None],
                                     use_cache=False).last_hidden_state[:,0]
                return unembed(model,hidden)

            if audit_batch is not None:
                steps = replay_fidelity(full,incremental,reference,caches,adapters,data,indices,cursor,eos)
                write_json(work/"ragged-cache-fidelity-trace.json", {"protocol":"kam-l4-retrospective-cache-trace-v1",
                    "device":device,"seed":seed,"audit_batch":audit_batch,"width":width,"lengths":lengths,
                    "question_ids":[r["question_id"] for r in rows],"steps":steps,"manifest_sha256":digest(manifest),
                    "adapter_sha256":receipt["adapter_sha256"],"source_sha256":digest(Path(__file__))})
                return

            if width not in warmed:
                with reference.installed():
                    full(data,indices,cursor-1,0)
                for cache in caches.values():
                    with cache.installed(),adapters.installed():
                        for offset in range(DECODE_CAP):
                            incremental(cache,data,indices,cursor+offset-1,offset)
                    cache.cache.clear()
                    adapters.cache.clear()
                warmed.add(width)
            rotation = (start//BATCH+SEEDS.index(seed)) % len(arms)
            order = arms[rotation:] + arms[:rotation]
            captured = {}
            for arm in order:
                if arm in caches:
                    cache = caches[arm]
                    with cache.installed(),adapters.installed():
                        captured[arm] = trace(partial(incremental,cache),data,indices,cursor,eos,record_history=False)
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
            if static_l4:
                no_copy = captured["static"]
                batch["static_first_logits_exact"] = torch.equal(a["first_logits"],no_copy["first_logits"])
                for label, baseline in (("uncached",a),("gathered",b)):
                    batch[f"static_exact_outputs_vs_{label}"] = ((baseline["ids"]==no_copy["ids"]).all(dim=-1)
                        & (baseline["counts"]==no_copy["counts"])).tolist()
            batches.append(batch)
    stem = "static-cache" if static_l4 else "ragged-cache"
    write_json(work/f"{stem}-{seed}.json",{"protocol":protocol,"gpu":device,"seed":seed,"manifest_sha256":digest(manifest),
        "adapter_sha256":receipt["adapter_sha256"],"batches":batches,"runtime_sha256":{
            name:digest(Path(__file__).with_name(name)) for name in (
                Path(__file__).name,"kam_ragged_cached_window.py","kam_exact_sparse_readout.py",
                "kam_answer_abstention_fit.py","eval_kam_backbone_shortlist.py","eval_kam_long_sparse.py")}})


def summarize(work, static_l4=False):
    manifest = work/"ragged-cache-manifest.json"
    spec = read(manifest)
    protocol = PORTABLE_PROTOCOL if static_l4 else PROTOCOL
    arms = PORTABLE_ARMS if static_l4 else ARMS
    cases = spec["cases"][:16] if static_l4 else spec["cases"]
    expected = [r["question_id"] for r in cases]
    cutoff = read(work/"qasper-choice.json")
    receipts, hashes = [], {}
    for seed in SEEDS:
        stem = "static-cache" if static_l4 else "ragged-cache"
        p = work/f"{stem}-{seed}.json"
        row = read(p)
        assert (row["protocol"],row["seed"],row["manifest_sha256"]) == (protocol,seed,digest(manifest))
        if static_l4:
            assert row["gpu"] == L4
        assert row["adapter_sha256"] == cutoff["adapter_sha256"][str(seed)]
        assert [k for b in row["batches"] for k in b["ids"]] == expected
        receipts.append(row["batches"])
        hashes[p.stem] = digest(p)
    counts = len(SEEDS)*len(expected)
    exact = sum(sum(b["exact_outputs"]) for packet in receipts for b in packet)
    first = all(b["first_logits_exact"] for packet in receipts for b in packet)
    latency = {arm:{key:np.array([[b["arms"][arm][key] for b in packet] for packet in receipts])
                    for key in ("first_seconds","generation_seconds","peak_bytes")} for arm in arms}
    observed = 1-latency["cached"]["generation_seconds"]/latency["uncached"]["generation_seconds"]
    draws = np.random.default_rng(731997).integers(observed.shape[1],size=(10000,observed.shape[1]))
    saving = float(np.median(observed))
    native = np.array([r["cohort"] == NATIVE for r in cases])
    quality = {}
    for arm in arms:
        rows = [[r for b in p for r in b["arms"][arm]["answers"]] for p in receipts]
        quality[arm] = {key:float(np.array([[r[key] for r in p] for p in rows])[:,keep].mean()) for key,keep in (
            ("answer_f1",~native),("answer_em",~native),("abstained",native))}
    summary = {"protocol":protocol,"raw_sha256":hashes,"presentations":counts,"exact_output_count":exact,"first_logits_exact":first,
            "paired_median_completion_fraction_saved":saving,"batch_bootstrap95_given_seeds":np.quantile(
                np.median(observed[:,draws],axis=(0,2)),(.025,.975)).tolist(),
            "passes":exact == counts and first and saving >= .25,"quality":quality,"telemetry":{
                arm:{key:dict(zip(("p50","p95"),np.quantile(v,(.5,.95)).tolist(),strict=True)) for key,v in t.items()}
                for arm,t in latency.items()}}
    if static_l4:
        first_static = all(b["static_first_logits_exact"] for packet in receipts for b in packet)
        static = {"first_logits_exact":first_static}
        for timing_arm, reference in (("uncached","uncached"),("cached","gathered")):
            static_observed = 1-latency["static"]["generation_seconds"]/latency[timing_arm]["generation_seconds"]
            matches = sum(sum(b[f"static_exact_outputs_vs_{reference}"]) for packet in receipts for b in packet)
            static[f"vs_{reference}"] = {"matching_outputs":matches,"paired_median_generation_fraction_saved":float(np.median(static_observed)),
                "batch_bootstrap95_given_seeds":np.quantile(np.median(static_observed[:,draws],axis=(0,2)),(.025,.975)).tolist()}
        static["passes"] = first_static and all(static[f"vs_{k}"]["matching_outputs"] == counts for k in ("uncached","gathered")) \
            and static["vs_uncached"]["paired_median_generation_fraction_saved"] >= .25
        summary["static"] = static
    return summary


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
            c.add_argument("--audit-batch",type=int)
        if action != "freeze":
            c.add_argument("--static-l4",action="store_true")
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.manifest,a.output)
    elif a.action == "run":
        run(a.work,a.qasper,a.root,a.source,a.checkpoints,a.seed,a.static_l4,a.audit_batch)
    else:
        write_json(a.output,summarize(a.work,a.static_l4))
