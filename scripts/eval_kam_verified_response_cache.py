#!/usr/bin/env python3
"""Verify a cached greedy proposal in one full padded forward, then repair any suffix."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_kam_natural_data import digest
from diagnose_kam_window_cache import trace
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, DECODE_CAP, SEEDS, keyed, read


PROTOCOL = "kam-qasper-verified-response-cache-l4-v1"
DEVICE = "NVIDIA L4"
ARMS = ("uncached", "verified")


def freeze(original, cache, output):
    spec, previous = read(original), read(cache)
    assert previous["qas_manifest_sha256"] == digest(original)
    reserved = {r["paper_id"] for r in previous["cases"]}
    cases = [r for r in spec["cases"]["test"] if r["paper_id"] not in reserved and 1024 < r["input_tokens"] <= 4096-DECODE_CAP]
    assert len(cases) == len(set(r["paper_id"] for r in cases)) == 16
    ordered = sorted(cases,key=lambda r:(r["input_tokens"],r["question_id"]))
    public = [{k:r[k] for k in ("paper_id","question_id","cohort","input_sha256","input_tokens")} for r in ordered]
    write_json(output,{"protocol":PROTOCOL,"original_manifest_sha256":digest(original),"prior_cache_sha256":digest(cache),
        "original_packet_sha256":spec["files_sha256"]["test"],"device":DEVICE,"seeds":SEEDS,"cases":public})


def first_mismatch(proposal, counts, stop_tokens, verified):
    steps = torch.arange(verified.size(1),device=verified.device)
    expected = torch.where(steps < counts[:,None],proposal[:,:verified.size(1)],stop_tokens[:,None])
    bad = ((steps <= counts[:,None]) & (verified != expected)).any(dim=0).nonzero()
    return None if not bad.numel() else int(bad[0,0])


def copy_generated(data, indices, cursor, tokens):
    positions = cursor[:,None]+torch.arange(tokens.size(1),device=data.device)
    data[indices[:,None],positions] = tokens


def repair_suffix(full, data, indices, cursor, eos, proposal, verified, start, *, as_proposal=False):
    output = proposal["ids"].clone()
    output[:,start:] = 0
    work = data.clone()
    copy_generated(work,indices,cursor,output[:,:start])
    active = proposal["counts"] >= start
    counts = proposal["counts"].clamp_max(start)
    if as_proposal:
        stops = torch.where(active,0,proposal["stop_tokens"])
    for step in range(start,DECODE_CAP):
        token = verified[:,start] if step == start else full(work,indices,cursor+step-1,step).argmax(dim=-1)
        stop = (token[:,None] == eos).any(dim=-1) & active
        if as_proposal:
            stops = torch.where(stop,token,stops)
        active &= ~stop
        counts += active
        output[:,step] = torch.where(active,token,0)
        work[indices,cursor+step] = output[:,step]
        if not bool(active.any()):
            break
    return {"ids":output,"counts":counts,"stop_tokens":stops} if as_proposal else (output,counts)


def verifier(model, data, indices, cursor, proposal):
    from eval_kam_qasper_sufficiency import unembed

    steps = min(DECODE_CAP,int(proposal["counts"].max())+1)
    tape = proposal["ids"].clone()
    stopped = proposal["counts"] < DECODE_CAP
    tape[indices[stopped],proposal["counts"][stopped]] = proposal["stop_tokens"][stopped]
    work = data.clone()
    copy_generated(work,indices,cursor,tape)
    hidden = model.model(input_ids=work,use_cache=False).last_hidden_state
    target = torch.stack([unembed(model,hidden[indices,cursor+i-1]).argmax(dim=-1) for i in range(steps)],dim=1)
    return target, first_mismatch(proposal["ids"],proposal["counts"],proposal["stop_tokens"],target)


def run(work, qasper, root, source, checkpoints, seed, repair_trace=None, retry_rejected=False):
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import RaggedCachedAdapters, StaticRaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer
    from prepare_kam_qasper_open_answer import measure, publisher_grader

    manifest, original, packet = work/"verified-cache-manifest.json", qasper/"manifest.json", qasper/"test.json"
    trace_lock = None
    assert not retry_rejected or repair_trace is not None
    if repair_trace is not None:
        manifest = work/"ragged-cache-manifest.json"
        trace_lock = read(repair_trace)
    spec, initial = read(manifest), read(original)
    assert torch.cuda.get_device_name() == DEVICE
    if trace_lock is None:
        assert spec["protocol"] == PROTOCOL
        assert (spec["original_manifest_sha256"],spec["original_packet_sha256"]) == (digest(original),digest(packet))
        assert spec["prior_cache_sha256"] == digest(work/"ragged-cache-manifest.json")
        cases = spec["cases"]
    else:
        assert trace_lock["protocol"] == "kam-l4-retrospective-cache-trace-v1"
        assert (trace_lock["seed"], trace_lock["device"], trace_lock["manifest_sha256"]) == (seed, DEVICE, digest(manifest))
        assert (spec["qas_manifest_sha256"],spec["test_packet_sha256"]) == (digest(original),digest(packet))
        by_id = {r["question_id"]:r for r in spec["cases"]}
        cases = [by_id[qid] for qid in trace_lock["question_ids"]]
        assert len(cases) == BATCH
    material = {r["question_id"]:r for r in read(packet)}
    selected = []
    for case in cases:
        row = material[case["question_id"]]
        assert case == {k:row[k] for k in case} and keyed(row["ids"]) == case["input_sha256"]
        selected.append(row)
    _, model, stack, _, receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")),
                                              expected_device=DEVICE)
    grade, grader_sha = publisher_grader(qasper/"qasper-test-and-evaluator-v0.3.tgz")
    assert grader_sha == initial["grader_sha256"]
    assert receipt["adapter_sha256"] == read(qasper/"choice.json")["adapter_sha256"][str(seed)]
    tokenizer, tokenizer_file = load_locked_tokenizer(root)
    assert digest(tokenizer_file) == initial["source_inputs"]["tokenizer_sha256"]
    stack.context(None,False)
    eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
    reference, cache = RaggedAttention(model), StaticRaggedWindowCache(model)
    reference.mode = "tail-32"
    batches, warmed = [], set()
    with torch.inference_mode(),mixed_precision():
        for start in range(0,len(selected),BATCH):
            rows = selected[start:start+BATCH]
            data, indices, cursor, lengths = batch_tokens(reference,rows)
            width = data.size(1)
            if trace_lock is not None:
                assert (width, list(lengths), receipt["adapter_sha256"]) == (
                    trace_lock["width"], trace_lock["lengths"], trace_lock["adapter_sha256"])
            adapters = RaggedCachedAdapters(stack,width)

            def full(work_ids, ix, positions, _step):
                return project(model,work_ids,ix,positions)

            def incremental(work_ids, ix, positions, step):
                if step == 0:
                    cache.reset(reference.plan,data.device)
                    adapters.reset()
                    return full(work_ids,ix,positions,step)
                cache.advance(positions,tuple(n+step for n in lengths))
                adapters.advance(positions,ix)
                hidden = model.model(input_ids=work_ids[ix,positions][:,None],position_ids=positions[:,None],
                                     use_cache=False).last_hidden_state[:,0]
                return unembed(model,hidden)

            def one_pass(retry=False):
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                start_at = perf_counter()
                with cache.installed(),adapters.installed():
                    proposal = trace(incremental,data,indices,cursor,eos,record_history=False,record_stop=True)
                cache.cache.clear()
                adapters.cache.clear()
                proposed_at = perf_counter()
                if retry:
                    cache.reset(reference.plan,data.device)
                    adapters.reset()
                    with cache.installed(),adapters.installed():
                        tokens, miss = verifier(model,data,indices,cursor,proposal)
                else:
                    with reference.installed():
                        tokens, miss = verifier(model,data,indices,cursor,proposal)
                verified_at = perf_counter()
                second_miss, retried_at, checked_at = None,verified_at,verified_at
                revised = proposal
                if retry and miss is not None:
                    with cache.installed(),adapters.installed():
                        revised = repair_suffix(incremental,data,indices,cursor,eos,proposal,tokens,miss,as_proposal=True)
                    retried_at = perf_counter()
                    cache.cache.clear()
                    adapters.cache.clear()
                    with reference.installed():
                        tokens, second_miss = verifier(model,data,indices,cursor,revised)
                    checked_at = perf_counter()
                cache.cache.clear()
                adapters.cache.clear()
                residual = second_miss if retry else miss
                if residual is None:
                    ids, counts = revised["ids"],revised["counts"]
                else:
                    with reference.installed():
                        ids, counts = repair_suffix(full,data,indices,cursor,eos,revised,tokens,residual)
                torch.cuda.synchronize()
                end = perf_counter()
                return {"ids":ids,"counts":counts,"first_logits":proposal["first_logits"],
                    "proposed_ids":proposal["ids"],"proposed_counts":proposal["counts"],"first_mismatch_step":miss,
                    "first_seconds":proposal["first_seconds"],"generation_seconds":end-start_at,
                    "parts_seconds":{"proposal":proposed_at-start_at,"verification":verified_at-proposed_at,"repair":end-checked_at},
                    "retry":{"second_mismatch_step":second_miss,
                             "proposal_seconds":retried_at-verified_at,"verification_seconds":checked_at-retried_at},
                    "peak_bytes":torch.cuda.max_memory_allocated()-allocated}

            if width not in warmed:
                with reference.installed():
                    full(data,indices,cursor-1,0)
                with cache.installed(),adapters.installed():
                    incremental(data,indices,cursor-1,0)
                    incremental(data,indices,cursor,1)
                cache.cache.clear()
                adapters.cache.clear()
                warmed.add(width)
            order = ARMS if (start//BATCH+SEEDS.index(seed))%2 == 0 else ARMS[::-1]
            outcome = {}
            for arm in order:
                if arm == "verified":
                    outcome[arm] = one_pass()
                else:
                    with reference.installed():
                        outcome[arm] = trace(full,data,indices,cursor,eos,record_history=False)
            baseline, test = (outcome[name] for name in ARMS)
            exact = ((baseline["ids"] == test["ids"]).all(dim=-1) & (baseline["counts"] == test["counts"])).tolist()
            original = ((baseline["ids"] == test["proposed_ids"]).all(dim=-1)
                        & (baseline["counts"] == test["proposed_counts"])).tolist()
            scores = {arm:[measure(grade,tokenizer.decode(ids[:count],skip_special_tokens=True),row["gold"])
                for ids,count,row in zip(outcome[arm]["ids"].tolist(),outcome[arm]["counts"].tolist(),rows,strict=True)]
                for arm in ARMS}
            batches.append({"ids":[r["question_id"] for r in rows],"width":width,"lengths":lengths,"order":order,
                "verified_exact":exact,"proposed_exact":original,"first_logits_exact":torch.equal(baseline["first_logits"],test["first_logits"]),
                "first_mismatch_step":test["first_mismatch_step"],"parts_seconds":test["parts_seconds"],"answers":scores,
                "telemetry":{arm:{k:outcome[arm][k] for k in ("first_seconds","generation_seconds","peak_bytes")} for arm in ARMS}})
            if retry_rejected:
                retried = one_pass(retry=True)
                exact_retry = ((baseline["ids"] == retried["ids"]).all(dim=-1)
                               & (baseline["counts"] == retried["counts"])).tolist()
                batches[-1]["retried"] = {"exact":exact_retry,"first_mismatch_step":retried["first_mismatch_step"],
                    "first_logits_exact":torch.equal(baseline["first_logits"],retried["first_logits"]),
                    "parts_seconds":retried["parts_seconds"],"generation_seconds":retried["generation_seconds"],
                    "peak_bytes":retried["peak_bytes"],**retried["retry"]}
    name = f"verified-cache-{seed}.json"
    context = {}
    if trace_lock is not None:
        name = "verified-cache-suffix-repair.json"
        previous = [(s["offset"], i) for s in trace_lock["steps"]
                    for i,(active, match) in enumerate(zip(s["active"],s["top_one_matches"],strict=True))
                    if active and not match]
        assert previous
        first, row = previous[0]
        batch, = batches
        reproduced = batch["first_mismatch_step"] == first and not batch["proposed_exact"][row]
        context = {"trace_sha256":digest(repair_trace),"prior_first_mismatch_step":first,
                   "prior_first_mismatch_row":row,"reproduced":reproduced,
                   "passes":reproduced and all(batch["verified_exact"]) and batch["first_logits_exact"]}
        if retry_rejected:
            name = "verified-cache-suffix-retry.json"
            retry = batch["retried"]
            context["retry_passes"] = (context["passes"] and retry["first_mismatch_step"] == first
                and all(retry["exact"]) and retry["first_logits_exact"] and retry["second_mismatch_step"] is None)
    write_json(work/name,{"protocol":PROTOCOL,"device":DEVICE,"seed":seed,
        "manifest_sha256":digest(manifest),"adapter_sha256":receipt["adapter_sha256"],"batches":batches,
        "source_sha256":digest(Path(__file__)),**context})


def summarize(work):
    manifest = work/"verified-cache-manifest.json"
    spec, lock = read(manifest), read(work/"qasper-choice.json")
    expected = [r["question_id"] for r in spec["cases"]]
    packets, files = [], {}
    for seed in SEEDS:
        path = work/f"verified-cache-{seed}.json"
        row = read(path)
        assert (row["protocol"],row["device"],row["seed"],row["manifest_sha256"]) == (PROTOCOL,DEVICE,seed,digest(manifest))
        assert row["adapter_sha256"] == lock["adapter_sha256"][str(seed)]
        assert [qid for batch in row["batches"] for qid in batch["ids"]] == expected
        packets.append(row["batches"])
        files[path.stem] = digest(path)
    total = len(expected) * len(SEEDS)
    rows = [b for packet in packets for b in packet]
    matched = {k:sum(sum(row[k]) for row in rows) for k in ("verified_exact","proposed_exact")}
    first = all(row["first_logits_exact"] for row in rows)
    savings = np.array([[1-b["telemetry"]["verified"]["generation_seconds"]/b["telemetry"]["uncached"]["generation_seconds"]
                        for b in packet] for packet in packets])
    bootstrap = np.random.default_rng(731837).integers(savings.shape[1],size=(10000,savings.shape[1]))
    interval = np.quantile(np.median(savings[:,bootstrap],axis=(0,2)),(.025,.975)).tolist()
    telemetry = {arm:{k:dict(zip(("p50","p95"),np.quantile([r["telemetry"][arm][k] for r in rows],(.5,.95)).tolist(),strict=True))
        for k in ("first_seconds","generation_seconds","peak_bytes")} for arm in ARMS}
    quality = {arm:{k:float(np.mean([x[k] for r in rows for x in r["answers"][arm]])) for k in ("answer_f1","answer_em","abstained")}
               for arm in ARMS}
    saving = float(np.median(savings))
    return {"protocol":PROTOCOL,"raw_sha256":files,"manifest_sha256":digest(manifest),"presentations":total,
        "device":DEVICE,"matching":matched,"first_logits_exact":first,"telemetry":telemetry,"quality":quality,
        "repair_batch_count":sum(row["first_mismatch_step"] is not None for row in rows),"batches":len(rows),
        "paired_median_generation_fraction_saved":saving,"paired_batch_bootstrap95_given_seeds":interval,
        "passes":matched["verified_exact"] == total and first and saving >= .25}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    for mode,names in (("freeze",("original","prior","output")),("run",("work","qasper","root","source","checkpoints")),
                       ("summary",("work","output"))):
        sub = commands.add_parser(mode)
        for name in names:
            sub.add_argument(name,type=Path)
        if mode == "run":
            sub.add_argument("seed",type=int,choices=SEEDS)
            sub.add_argument("--repair-trace",type=Path)
            sub.add_argument("--retry-rejected",action="store_true")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args.original,args.prior,args.output)
    elif args.action == "run":
        run(args.work,args.qasper,args.root,args.source,args.checkpoints,args.seed,args.repair_trace,args.retry_rejected)
    else:
        write_json(args.output,summarize(args.work))
