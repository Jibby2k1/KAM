#!/usr/bin/env python3
"""Benchmark mirrored scoring with a shared causal prefix cache."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from audit_kam_natural_data import digest, stable
from eval_kam_pretrained_endpoint_selection import literal
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import read

PROTOCOL = "kam-shared-prefix-mirroring-v1"
LENGTHS = (4096,8192)
TARGET = 32
POLICIES = ("batched", "serial", "forked-cache")
LEGACY_SOURCES = {
    "d9ac53ed149c8feb0c92f7ecef4210fa5fcdbc35ae0205a4d7cc1dc684ed1728",
    "6b01914a7c0a673fb2b67d2d63b65fb6af2ab92a6f7927415046d266e99f862e",
}


def freeze(source, root, work, *, target=TARGET):
    from prepare_kam_long_sparse import display, load_locked_tokenizer
    from prepare_kam_natural_router import title_key

    tokenizer, token_path = load_locked_tokenizer(root)
    raw = read(source)
    bank = raw["filler_bank"]
    key = "KAM_DISTRACTOR_INSERT"
    split = "KAM_SUFFIX_INSERT"

    def encode(text, limit=None):
        return tokenizer.encode(text, add_special_tokens=False,
                                **({"max_length":limit,"truncation":True} if limit else {}))

    ranked = sorted(raw["cases"],key=lambda row:stable(PROTOCOL + row["id"]))
    found, public = [], []
    for row in ranked:
        earlier,gold,foil = [tokenizer.decode(encode(display(row[k]),256)) for k in ("earlier","gold","foil")]
        if not literal(row["anchor"],earlier) or not literal(row["anchor"],gold):
            continue
        if not any(literal(alias,gold) for alias in row["answers"]) or any(literal(alias,foil) for alias in row["answers"]):
            continue
        # The prefix keeps its ordering. The suffix alone assigns answer slots.
        gold_number = 1 + (int(stable(row["id"])[0],16)%2)
        one,two = (gold,foil) if gold_number==1 else (foil,gold)
        message = (
            "Select the endpoint passage that answers the question. Use the earlier passage to find the "
            "right entity. Reply with the letter assigned to that passage at the end.\n\n"
            f"Question:\n{row['question']}\n\nEarlier passage:\n{earlier}\n\nOther passages:\n{key}"
            f"\n\nEndpoint passage 1:\n{one}\n\nEndpoint passage 2:\n{two}\n\n{split}"
        )
        prompt = tokenizer.apply_chat_template([{"role":"user","content":message}],tokenize=False,
                                                add_generation_prompt=True)
        context, chat_end = prompt.split(split)
        left,right = map(encode,context.split(key))
        end = encode(chat_end)
        suffix = [encode(f"A means passage {a}. B means passage {3-a}.\n\nChoice:") + end for a in (1,2)]
        assert suffix[0]!=suffix[1] and len(suffix[0])==len(suffix[1])
        labels = [int(a!=gold_number) for a in (1,2)]
        filler, ids = [], []
        blocked = {title_key(row[name]["title"]) for name in ("earlier","gold","foil")}
        offset = int(stable(PROTOCOL+row["id"])[:8],16)%len(bank)
        for doc in row["distractors"] + bank[offset:] + bank[:offset]:
            name, text = title_key(doc["title"]), display(doc)
            if name in blocked or any(literal(alias,text) for alias in (row["anchor"],*row["answers"])):
                continue
            filler.extend(encode(text+"\n\n",384))
            blocked.add(name)
            ids.append(doc["id"])
            if len(filler)>=max(LENGTHS):
                break
        assert len(filler)>=max(LENGTHS)
        prefixes = {str(n):left+filler[:n-len(left)-len(right)-len(suffix[0])]+right for n in LENGTHS}
        assert all(len(prefixes[str(n)])+len(suffix[0])==n for n in LENGTHS)
        entry = {"id":row["id"],"family":row["family"],"labels":labels,"prefixes":prefixes,"suffixes":suffix}
        found.append(entry)
        public.append({"id":row["id"],"family":row["family"],"order_gold_slots":labels,"suffix_tokens":len(suffix[0]),
                       "filler_ids":ids})
        if len(found)==target:
            break
    assert len(found)==target and len({r["id"] for r in found})==target
    work.mkdir(parents=True,exist_ok=True)
    data = work/"mirror-inputs.json"
    write_json(data,found)
    write_json(work/"mirror-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(source),"tokenizer_sha256":digest(token_path),
                "inputs_sha256":digest(data),"lengths":LENGTHS,"panels":public})


def run(work, root, expected, length_filter):
    import torch
    from torch.profiler import profile, ProfilerActivity

    from kam_adapter_preservation import load_registered_model, model_identity

    spec = work/"mirror-manifest.json"
    config = read(spec)
    file = work/"mirror-inputs.json"
    assert config["protocol"]==PROTOCOL and digest(file)==config["inputs_sha256"]
    cases = read(file)
    assert [r["id"] for r in cases]==[r["id"] for r in config["panels"]]
    gpu = torch.cuda.get_device_name()
    assert gpu==expected
    model, tokenizer = load_registered_model(root)
    assert digest(root/"model"/"tokenizer.json")==config["tokenizer_sha256"]
    choices = [tokenizer.encode(i,add_special_tokens=False) for i in ("A","B")]
    assert all(len(v)==1 for v in choices) and choices[0]!=choices[1]
    letters = [v[0] for v in choices]

    def state(ids,**kwargs):
        return model.model(input_ids=ids,**kwargs)

    def score(last):
        return model.lm_head(last[:,-1])[:,letters].float()

    def run_once(policy, prefix, suffixes, all_tokens):
        if policy=="batched":
            return score(state(all_tokens,use_cache=False).last_hidden_state)
        if policy=="serial":
            return torch.cat([score(state(inp,use_cache=False).last_hidden_state) for inp in all_tokens.split(1)])
        kv = state(prefix,use_cache=True).past_key_values
        assert kv.get_seq_length()==prefix.shape[1] and hasattr(kv,"batch_repeat_interleave")
        kv.batch_repeat_interleave(2)
        return score(state(suffixes,past_key_values=kv,use_cache=True).last_hidden_state)

    output, dispatch = {}, {}
    lengths = (length_filter,) if length_filter is not None else LENGTHS
    with torch.inference_mode():
        for length in lengths:
            records = []
            for index,row in enumerate(cases):
                prefix = torch.tensor([row["prefixes"][str(length)]],device="cuda")
                suffix = torch.tensor(row["suffixes"],device="cuda")
                full = torch.cat((prefix.expand(2,-1),suffix),dim=1)
                assert full.shape==(2,length) and torch.equal(full[0,:prefix.size(1)],full[1,:prefix.size(1)])
                if index==0:
                    dispatch[str(length)]={}
                    for arm in POLICIES:
                        run_once(arm,prefix,suffix,full)
                        torch.cuda.synchronize()
                        with profile(activities=[ProfilerActivity.CPU]) as trace:
                            run_once(arm,prefix,suffix,full)
                            torch.cuda.synchronize()
                        dispatch[str(length)][arm]=[{"operator":line.key,"calls":line.count}
                            for line in trace.key_averages()
                            if "attention" in line.key and line.key.startswith("aten::")]
                        assert dispatch[str(length)][arm]
                arms = {arm:[] for arm in POLICIES}
                for rep in range(3):
                    cut=(index+rep)%len(POLICIES)
                    for arm in POLICIES[cut:]+POLICIES[:cut]:
                        torch.cuda.synchronize()
                        current=torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        start=perf_counter()
                        result=run_once(arm,prefix,suffix,full)
                        logits=result.tolist()
                        duration=(perf_counter()-start)*1000
                        assert torch.isfinite(result).all()
                        arms[arm].append({"time_ms":duration,"extra_bytes":torch.cuda.max_memory_allocated()-current,
                                          "ab_logits":logits})
                records.append({"id":row["id"],"labels":row["labels"],"arms":arms})
            output[str(length)]=records
    stage = "l4" if "L4" in gpu else "rtx6000"
    suffix = f"-{length_filter}" if length_filter is not None else ""
    write_json(work/f"mirror-{stage}{suffix}.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"manifest_sha256":digest(spec),
                "gpu":gpu,"model":model_identity(root)[:2],"dispatch":dispatch,"data":output})


def summary(work):
    import numpy as np

    manifest=work/"mirror-manifest.json"
    meta=read(manifest)
    rt={}
    receipts={}
    for device in ("rtx6000","l4"):
        whole=work/f"mirror-{device}.json"
        paths=[whole] if whole.exists() else [work/f"mirror-{device}-{length}.json" for length in LENGTHS]
        rows_by_width, dispatch = {}, {}
        for path in paths:
            raw=read(path)
            assert raw["manifest_sha256"]==digest(manifest)
            assert raw["source_sha256"] in {digest(Path(__file__)), *LEGACY_SOURCES}
            assert raw["protocol"]==PROTOCOL
            if rows_by_width:
                assert verified_model==raw["model"] and verified_gpu==raw["gpu"]
            else:
                verified_model,verified_gpu=raw["model"],raw["gpu"]
            assert set(rows_by_width).isdisjoint(raw["data"])
            rows_by_width.update(raw["data"])
            dispatch.update(raw["dispatch"])
            receipts[path.stem]=digest(path)
        assert set(map(int,rows_by_width))==set(LENGTHS)
        model_results={}
        for length,rows in rows_by_width.items():
            assert [r["id"] for r in rows]==[r["id"] for r in meta["panels"]]
            signs=np.array([r["labels"] for r in rows])*2-1
            arms={}
            timings={}
            pooled, logits_bank={},{}

            for arm in POLICIES:
                inputs=[r["arms"][arm] for r in rows]
                timings[arm]=[median(v["time_ms"] for v in row) for row in inputs]
                mem=[median(v["extra_bytes"] for v in row) for row in inputs]
                logits=np.asarray([[m["ab_logits"] for m in row] for row in inputs])
                assert logits.shape==(len(rows),3,2,2)
                logits_bank[arm]=logits
                margin=(logits[...,1]-logits[...,0])*signs[:,None,:]
                pooled[arm]=margin.mean(axis=-1)
                arms[arm]={"p50_p95_ms":np.quantile(timings[arm],(.5,.95)).tolist(),
                           "max_ab_logit_error_vs_batched":float(np.max(np.abs(logits-logits_bank["batched"]))),
                           "pooled_choice_matches":int((np.sign(pooled[arm])==np.sign(pooled["batched"])).sum()),
                           "pooled_correct":int((pooled[arm]>0).sum()),
                           "repeat_observations":pooled[arm].size,
                           "p50_peak_allocated_extra_bytes":median(mem)}
            reduction=median([1-a/b for a,b in zip(timings["forked-cache"],timings["batched"],strict=True)])
            model_results[length]={"arms":arms,"paired_median_speed_gain":reduction,
                "passes":arms["forked-cache"]["pooled_choice_matches"]==arms["forked-cache"]["repeat_observations"]
                         and reduction>=.20}
        rt[device]={"model":verified_model,"device":verified_gpu,"dispatch":dispatch,"metrics":model_results}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"raw_sha256":receipts,"devices":rt}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest="mode",required=True)
    prep=cmd.add_parser("freeze")
    for name in ("source","model","output"):
        prep.add_argument(name,type=Path)
    infer=cmd.add_parser("run")
    infer.add_argument("work",type=Path)
    infer.add_argument("model",type=Path)
    infer.add_argument("gpu")
    infer.add_argument("--length",type=int,choices=LENGTHS)
    agg=cmd.add_parser("summary")
    agg.add_argument("work",type=Path)
    agg.add_argument("output",type=Path)
    a=cli.parse_args()
    if a.mode=="freeze":
        freeze(a.source,a.model,a.output)
    elif a.mode=="run":
        run(a.work,a.model,a.gpu,a.length)
    else:
        write_json(a.output,summary(a.work))
