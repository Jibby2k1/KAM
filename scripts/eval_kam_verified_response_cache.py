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
WIDE_PROTOCOL = "kam-qasper-verified-response-cache-rtx-long-v1"
DEVICE = "NVIDIA L4"
WIDE_DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
ARMS = ("uncached", "verified")
WIDE_SHARD_SIZE = 16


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


def freeze_wide(original, cache, earlier, output):
    spec = read(original)
    first, second = read(cache), read(earlier)
    assert first["qas_manifest_sha256"] == second["original_manifest_sha256"] == digest(original)
    assert first["test_packet_sha256"] == second["original_packet_sha256"] == spec["files_sha256"]["test"]
    assert second["prior_cache_sha256"] == digest(cache)
    reserved = {r["paper_id"] for panel in (first,second) for r in panel["cases"]}
    cases = [r for r in spec["cases"]["test"] if r["paper_id"] not in reserved]
    assert len(cases) == len({r["paper_id"] for r in cases}) == 64
    assert all(4096 < r["input_tokens"] <= 8192-DECODE_CAP for r in cases)
    cases.sort(key=lambda r:(r["input_tokens"],r["question_id"]))
    fields = ("paper_id","question_id","cohort","input_sha256","input_tokens")
    write_json(output,{"protocol":WIDE_PROTOCOL,"original_manifest_sha256":digest(original),
        "original_packet_sha256":spec["files_sha256"]["test"],"prior_cache_sha256":digest(cache),
        "earlier_verified_cache_sha256":digest(earlier),"device":WIDE_DEVICE,"seeds":SEEDS,
        "shard_size":WIDE_SHARD_SIZE,"cases":[{k:r[k] for k in fields} for r in cases]})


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


def benchmark_batch(model, stack, reference, cache, data, indices, cursor, lengths, eos, order, warmed):
    """Use the same exact reader and cache instrumentation for every serving arm."""
    from eval_kam_qasper_open_answer import project
    from eval_kam_qasper_sufficiency import unembed
    from kam_ragged_cached_window import RaggedCachedAdapters

    assert reference.mode == cache.mode
    width = data.size(1)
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

    shape = (reference.mode, width)
    if shape not in warmed:
        with reference.installed():
            full(data,indices,cursor-1,0)
        with cache.installed(),adapters.installed():
            incremental(data,indices,cursor-1,0)
            incremental(data,indices,cursor,1)
        cache.cache.clear()
        adapters.cache.clear()
        warmed.add(shape)
    outcome = {}
    for arm in order:
        if arm in ("verified", "retried"):
            outcome[arm] = one_pass(retry=arm == "retried")
        elif arm == "cached":
            with cache.installed(),adapters.installed():
                outcome[arm] = trace(incremental,data,indices,cursor,eos,record_history=False)
            cache.cache.clear()
            adapters.cache.clear()
        else:
            assert arm == "uncached"
            with reference.installed():
                outcome[arm] = trace(full,data,indices,cursor,eos,record_history=False)
    return outcome


def run(work, qasper, root, source, checkpoints, seed, repair_trace=None, retry_rejected=False, shard=None):
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import StaticRaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer
    from prepare_kam_qasper_open_answer import measure, publisher_grader

    manifest, original, packet = work/"verified-cache-manifest.json", qasper/"manifest.json", qasper/"test.json"
    trace_lock = None
    if repair_trace is not None:
        manifest = work/"ragged-cache-manifest.json"
        trace_lock = read(repair_trace)
    spec, initial = read(manifest), read(original)
    wide = spec["protocol"] == WIDE_PROTOCOL
    device = WIDE_DEVICE if wide else DEVICE
    assert torch.cuda.get_device_name() == device
    assert not retry_rejected or repair_trace is not None or wide
    assert (shard is not None) == wide
    test_arms = (*ARMS,"retried") if retry_rejected else ARMS
    if trace_lock is None:
        assert spec["protocol"] in (PROTOCOL,WIDE_PROTOCOL) and spec["device"] == device
        assert (spec["original_manifest_sha256"],spec["original_packet_sha256"]) == (digest(original),digest(packet))
        assert spec["prior_cache_sha256"] == digest(work/"ragged-cache-manifest.json")
        cases = spec["cases"]
        if wide:
            assert spec["earlier_verified_cache_sha256"] == digest(work/"earlier-verified-cache-manifest.json")
            assert retry_rejected and spec["shard_size"] == WIDE_SHARD_SIZE
            assert 0 <= shard < len(cases)//WIDE_SHARD_SIZE
            cases = cases[shard*WIDE_SHARD_SIZE:(shard+1)*WIDE_SHARD_SIZE]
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
                                              expected_device=device)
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
            rotation = (start//BATCH+SEEDS.index(seed)+(shard or 0)) % len(test_arms)
            order = test_arms[rotation:]+test_arms[:rotation]
            outcome = benchmark_batch(model,stack,reference,cache,data,indices,cursor,lengths,eos,order,warmed)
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
                retried = outcome["retried"]
                exact_retry = ((baseline["ids"] == retried["ids"]).all(dim=-1)
                               & (baseline["counts"] == retried["counts"])).tolist()
                batches[-1]["retried"] = {"exact":exact_retry,"first_mismatch_step":retried["first_mismatch_step"],
                    "first_logits_exact":torch.equal(baseline["first_logits"],retried["first_logits"]),
                    "parts_seconds":retried["parts_seconds"],"generation_seconds":retried["generation_seconds"],
                    "peak_bytes":retried["peak_bytes"],**retried["retry"]}
    name = f"verified-cache-{seed}.json"
    context = {}
    if wide:
        name = f"verified-cache-rtx-{seed}-{shard}.json"
        context["shard"] = shard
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
    write_json(work/name,{"protocol":WIDE_PROTOCOL if wide else PROTOCOL,"device":device,"seed":seed,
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


def summarize_wide(work):
    manifest = work/"verified-cache-manifest.json"
    spec, choice = read(manifest), read(work/"qasper-choice.json")
    cases = spec["cases"]
    assert spec["protocol"] == WIDE_PROTOCOL and spec["device"] == WIDE_DEVICE
    assert spec["shard_size"] == WIDE_SHARD_SIZE
    hashes, seed_batches = {}, []
    for seed in SEEDS:
        group = []
        for shard, start in enumerate(range(0,len(cases),WIDE_SHARD_SIZE)):
            path = work/f"verified-cache-rtx-{seed}-{shard}.json"
            packet = read(path)
            assert (packet["protocol"],packet["device"],packet["seed"],packet["shard"]) == (WIDE_PROTOCOL,WIDE_DEVICE,seed,shard)
            assert packet["manifest_sha256"] == digest(manifest)
            assert packet["adapter_sha256"] == choice["adapter_sha256"][str(seed)]
            assert [qid for b in packet["batches"] for qid in b["ids"]] == [
                c["question_id"] for c in cases[start:start+WIDE_SHARD_SIZE]]
            group.extend(packet["batches"])
            hashes[path.stem] = digest(path)
        seed_batches.append(group)
    batches = [b for group in seed_batches for b in group]
    total = len(cases)*len(SEEDS)
    base = np.array([[b["telemetry"]["uncached"]["generation_seconds"] for b in g] for g in seed_batches])
    sampled = np.random.default_rng(731837).integers(base.shape[1],size=(10000,base.shape[1]))
    arms = {}
    for arm in (*ARMS,"retried"):
        if arm == "retried":
            matrix = np.array([[b["retried"]["generation_seconds"] for b in g] for g in seed_batches])
            exact = sum(sum(b["retried"]["exact"]) for b in batches)
            first = all(b["retried"]["first_logits_exact"] for b in batches)
            peak = [b["retried"]["peak_bytes"] for b in batches]
        else:
            matrix = np.array([[b["telemetry"][arm]["generation_seconds"] for b in g] for g in seed_batches])
            exact = total if arm == "uncached" else sum(sum(b["verified_exact"]) for b in batches)
            first = arm == "uncached" or all(b["first_logits_exact"] for b in batches)
            peak = [b["telemetry"][arm]["peak_bytes"] for b in batches]
        saved = 1-matrix/base
        median = float(np.median(saved))
        arms[arm] = {"exact_outputs":exact,"bitwise_first_logits":first,"median_paired_time_saved":median,
            "paired_batch_bootstrap95":np.quantile(np.median(saved[:,sampled],axis=(0,2)),(.025,.975)).tolist(),
            "generation_p50_p95":np.quantile(matrix,(.5,.95)).tolist(),"peak_bytes_p50_p95":np.quantile(peak,(.5,.95)).tolist(),
            "passes":exact == total and first and median >= .25}
    return {"protocol":WIDE_PROTOCOL,"device":WIDE_DEVICE,"test_papers":len(cases),"presentations":total,
            "batches":len(batches),"manifest_sha256":digest(manifest),"raw_sha256":hashes,"arms":arms,
            "first_proposals_exact":sum(sum(b["proposed_exact"]) for b in batches),
            "rejected_batches":sum(b["first_mismatch_step"] is not None for b in batches),
            "retry_rejected_batches":sum(b["retried"]["first_mismatch_step"] is not None for b in batches),
            "retry_uncached_fallback_batches":sum(b["retried"]["second_mismatch_step"] is not None for b in batches)}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    for mode,names in (("freeze",("original","prior","output")),("freeze-wide",("original","prior","earlier","output")),
                       ("run",("work","qasper","root","source","checkpoints")),("summary",("work","output")),
                       ("summary-wide",("work","output"))):
        sub = commands.add_parser(mode)
        for name in names:
            sub.add_argument(name,type=Path)
        if mode == "run":
            sub.add_argument("seed",type=int,choices=SEEDS)
            sub.add_argument("--repair-trace",type=Path)
            sub.add_argument("--retry-rejected",action="store_true")
            sub.add_argument("--shard",type=int)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args.original,args.prior,args.output)
    elif args.action == "freeze-wide":
        freeze_wide(args.original,args.prior,args.earlier,args.output)
    elif args.action == "run":
        run(args.work,args.qasper,args.root,args.source,args.checkpoints,args.seed,args.repair_trace,args.retry_rejected,args.shard)
    elif args.action == "summary":
        write_json(args.output,summarize(args.work))
    else:
        write_json(args.output,summarize_wide(args.work))
