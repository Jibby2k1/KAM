#!/usr/bin/env python3
"""Reuse the longest same-origin prefill across strided language-model evaluations."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_govreport_perplexity import CONTEXTS, MEMBER_SHA, PROTOCOL as SOURCE_PROTOCOL, STRIDE
from eval_kam_wikitext_full import DEVICE, read_adapter, target_windows
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-shared-strided-ppl-prefix-v1"
ARMS = ((0,"base-flash"), (SEEDS[0],"soft-linear"), (SEEDS[0],"top4-linear"))
METHODS = ("separate","shared-prefill","shared-prefill-and-logits")
REPEATS = 2
VOCAB_BATCH = 256


def requests(n,contexts):
    return [(context,left,begin,end) for context in contexts
            for left,begin,end in target_windows(n,context,STRIDE)]


def coalesce(plan):
    origins = defaultdict(list)
    for row in plan:
        origins[row[1]].append(row)
    return dict(sorted(origins.items()))


def interval_union(group):
    covered = []
    for _,_,begin,end in sorted(group,key=lambda r:(r[2],r[3])):
        if covered and begin<=covered[-1][1]:
            covered[-1][1] = max(covered[-1][1],end)
        else:
            covered.append([begin,end])
    assert all(l<r for l,r in covered)
    return covered


def logical_cost(panel,contexts):
    stages = defaultdict(lambda:dict.fromkeys(("prefills","prefill_rows","causal_pairs","vocab_rows"),0))
    for doc in panel:
        plan = requests(doc["tokens"],contexts)
        groups = coalesce(plan)
        left_right = {left:max(row[3] for row in rows) for left,rows in groups.items()}
        for method in METHODS:
            sizes = ([end-left-1 for _,left,_,end in plan] if method=="separate" else
                     [end-left-1 for left,end in left_right.items()])
            counts = stages[method]
            counts["prefills"] += len(sizes)
            counts["prefill_rows"] += sum(sizes)
            counts["causal_pairs"] += sum(n*(n+1)//2 for n in sizes)
            counts["vocab_rows"] += (sum(end-begin for _,_,begin,end in plan)
                if method!="shared-prefill-and-logits" else
                sum(end-begin for group in groups.values() for begin,end in interval_union(group)))
    return dict(stages)


def fixture():
    checked = 0
    for n in (2,17,2049,2050,4097,4098,8193,8194,10901,28673):
        plan = requests(n,CONTEXTS)
        groups = coalesce(plan)
        for context in CONTEXTS:
            assert [j for w,_,begin,end in plan if w==context for j in range(begin,end)]==list(range(1,n))
        for left,rows in groups.items():
            maximum = max(r[3] for r in rows)
            union = [j for begin,end in interval_union(rows) for j in range(begin,end)]
            assert union==sorted({j for _,_,a,b in rows for j in range(a,b)})
            for context,origin,begin,end in rows:
                assert origin==left and 0<=begin-left-1<end-left-1<=maximum-left-1<=max(CONTEXTS)
                checked += 1
    return checked


def freeze(data,work):
    source = data/"govreport-ppl-manifest.json"
    pin = read(source)
    assert pin["protocol"]==SOURCE_PROTOCOL and pin["publisher_member_sha256"]==MEMBER_SHA
    assert tuple(pin["contexts"])==CONTEXTS and pin["stride"]==STRIDE
    all_docs = sorted(pin["reports"],key=lambda r:(r["tokens"],r["id"]))
    assert len(all_docs)==200 and len({r["document_sha256"] for r in all_docs})==200
    quartiles = [all_docs[i:i+50] for i in range(0,len(all_docs),50)]
    sample = [r for group in quartiles for r in sorted(group,key=lambda row:stable(PROTOCOL+row["id"]))[:6]]
    output = work/"ppl-prefix-manifest.json"
    write_json(output,{"protocol":PROTOCOL,"parent_sha256":digest(source),"inputs_sha256":pin["inputs_sha256"],
        "source_sha256":digest(Path(__file__)),"cases":sample,"arithmetic_checks":fixture(),
        "sample_joint_cost":logical_cost(sample,CONTEXTS),"all_joint_cost":logical_cost(all_docs,CONTEXTS),
        "all_individual_context_cost":{str(w):logical_cost(all_docs,[w]) for w in CONTEXTS}})


def run(data,work,root,owner,index):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    assert torch.cuda.get_device_name()==DEVICE
    stamp = work/"ppl-prefix-manifest.json"
    lock = read(stamp)
    assert lock["protocol"]==PROTOCOL and lock["source_sha256"]==digest(Path(__file__))
    assert lock["arithmetic_checks"]==fixture()
    source = data/"govreport-ppl-manifest.json"
    raw = data/"govreport-tokens.u32"
    assert (digest(source),digest(raw))==(lock["parent_sha256"],lock["inputs_sha256"])
    pin = read(source)
    assert pin["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert list(model_identity(root)[:2])==pin["model"]
    seed,arm = ARMS[index]
    pinned = pin["checkpoint_lock"][f"{seed}-{arm}"]
    model,_ = load_registered_model(root)
    stack = read_adapter(model,root,owner,seed,arm,pinned)
    assert (stack is None)==(arm=="base-flash")

    def document(tokens,plan,method):
        def read_logits(hidden,labels):
            return torch.cat([
                F.cross_entropy(model.lm_head(part).float(),label,reduction="none")
                for part,label in zip(hidden.split(VOCAB_BATCH),labels.split(VOCAB_BATCH),strict=True)
            ])

        def prefill(left,end):
            return model.model(input_ids=tokens[left:end-1][None,:],use_cache=False).last_hidden_state[0]

        by_width = {}
        if method=="separate":
            for width,left,begin,end in plan:
                hidden = prefill(left,end)
                by_width[width,begin] = read_logits(hidden[begin-left-1:end-left-1],tokens[begin:end])
        else:
            for left,group in coalesce(plan).items():
                hidden = prefill(left,max(row[3] for row in group))
                if method=="shared-prefill":
                    for width,_,begin,end in group:
                        by_width[width,begin] = read_logits(hidden[begin-left-1:end-left-1],tokens[begin:end])
                else:
                    for lower,upper in interval_union(group):
                        combined = read_logits(hidden[lower-left-1:upper-left-1],tokens[lower:upper])
                        for width,_,begin,end in group:
                            if lower<=begin<end<=upper:
                                by_width[width,begin] = combined[begin-lower:end-lower]
        assert set(by_width)=={(width,begin) for width,_,begin,_ in plan}
        joined = torch.stack([torch.cat([by_width[w,start] for w,_,start,_ in plan if w==width])
                             for width in CONTEXTS])
        assert joined.shape==(len(CONTEXTS),len(tokens)-1)
        return joined

    sequence = np.fromfile(raw,dtype="<u4")
    outcomes = []
    operations = Random(626177)
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        for doc in lock["cases"]:
            start,count = doc["start"],doc["tokens"]
            tokens = torch.from_numpy(sequence[start:start+count].astype(np.int64)).cuda()
            plan = requests(count,CONTEXTS)
            if not outcomes:
                for method in METHODS:
                    document(tokens,plan,method)
                torch.cuda.synchronize()
            repetitions = []
            for _ in range(REPEATS):
                order = operations.sample(METHODS,len(METHODS))
                timing, arrays = {}, {}
                for method in order:
                    torch.cuda.synchronize()
                    resident = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    now = perf_counter()
                    values = document(tokens,plan,method)
                    torch.cuda.synchronize()
                    duration = perf_counter()-now
                    timing[method] = {"milliseconds":1000*duration,
                        "peak_increment_bytes":torch.cuda.max_memory_allocated()-resident}
                    arrays[method] = values.cpu().numpy()
                    del values
                reference = arrays["separate"].astype(np.float64)
                variant = {}
                for method,result in arrays.items():
                    delta = result.astype(np.float64)-reference
                    assert np.isfinite(result).all() and delta.shape==reference.shape
                    variant[method] = {**timing[method],"mean_delta_nll":delta.mean(axis=-1).tolist(),
                        "mean_abs_delta_nll":np.abs(delta).mean(axis=-1).tolist(),
                        "exact_share":(delta==0).mean(axis=-1).tolist(),"max_abs_delta_nll":np.abs(delta).max(axis=-1).tolist(),
                        "nll_sum":result.sum(axis=-1,dtype=np.float64).tolist()}
                repetitions.append(variant)
            outcomes.append({"id":doc["id"],"targets":count-1,"repeat":repetitions})
    write_json(work/f"ppl-prefix-reader-{index}.json",{"protocol":PROTOCOL,"index":index,"seed":seed,"arm":arm,
        "gpu":DEVICE,"torch":str(torch.__version__),"manifest_sha256":digest(stamp),
        "source_sha256":digest(Path(__file__)),"checkpoint":pinned,"docs":outcomes})


def summarize(work,output):
    manifest = work/"ppl-prefix-manifest.json"
    meta = read(manifest)
    assert meta["protocol"]==PROTOCOL and meta["arithmetic_checks"]==fixture()
    archived = {manifest.stem:digest(manifest)}
    panels = {}
    for index,(seed,arm) in enumerate(ARMS):
        path = work/f"ppl-prefix-reader-{index}.json"
        data = read(path)
        assert (data["protocol"],data["gpu"],data["index"],data["seed"],data["arm"])==(PROTOCOL,DEVICE,index,seed,arm)
        assert data["manifest_sha256"]==digest(manifest) and data["source_sha256"]==meta["source_sha256"]
        archived[path.stem] = digest(path)
        assert [(r["id"],r["targets"]) for r in data["docs"]]==[(r["id"],r["tokens"]-1) for r in meta["cases"]]
        records = data["docs"]
        assert all(len(r["repeat"])==REPEATS for r in records)
        base = np.asarray([[r["separate"]["milliseconds"] for r in doc["repeat"]] for doc in records])
        by_arm = {}
        for method in METHODS:
            out = [[r[method] for r in doc["repeat"]] for doc in records]
            numbers = np.asarray([[r["milliseconds"] for r in row] for row in out])
            errors = {name:np.asarray([[r[name] for r in row] for row in out]) for name in
                      ("mean_delta_nll","mean_abs_delta_nll","max_abs_delta_nll","exact_share","nll_sum")}
            base_sum = np.array([[r["separate"]["nll_sum"] for r in row["repeat"]] for row in records])
            token_count = REPEATS*sum(r["targets"] for r in records)
            max_delta = float(errors["max_abs_delta_nll"].max())
            max_abs_mean = float(errors["mean_abs_delta_nll"].max())
            max_mean = float(np.abs(errors["mean_delta_nll"]).max())
            quantiles = np.quantile(numbers,[.5,.95]).tolist()
            paired = float(np.median(1-numbers/base))
            memory = [r["peak_increment_bytes"] for row in out for r in row]
            passed = (max_delta<=.04 and max_abs_mean<=.003 and max_mean<=.001 and paired>=.15 and
                      quantiles[1]<=float(np.quantile(base,.95)))
            by_arm[method] = {"p50_p95_ms":quantiles,"paired_p50_saving":paired,
                "mean_exact_share":errors["exact_share"].mean(axis=(0,1)).tolist(),"max_abs_token_nll_shift":max_delta,
                "max_document_mean_absolute_nll_shift":max_abs_mean,"max_document_absolute_mean_nll_shift":max_mean,
                "ppl_relative_shift":np.expm1((errors["nll_sum"]-base_sum).sum(axis=(0,1))/token_count).tolist(),
                "max_increment_gib":max(memory)/(2**30),"gate":passed}
        panels[arm] = by_arm
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":archived,"reports":len(meta["cases"]),
        "arithmetic_checks":meta["arithmetic_checks"],"outputs":panels,"cost":meta["all_joint_cost"],
        "advance":{method:all(x[method]["gate"] for x in panels.values()) for method in METHODS[1:]}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="phase",required=True)
    for stage,fields in (("freeze",("data","work")),("run",("data","work","root","owner")),("summary",("work","output"))):
        command=sub.add_parser(stage)
        for field in fields:
            command.add_argument(field,type=Path)
        if stage=="run":
            command.add_argument("--index",type=int,choices=range(len(ARMS)),required=True)
    a=parser.parse_args()
    if a.phase=="freeze":
        freeze(a.data,a.work)
    elif a.phase=="run":
        run(a.data,a.work,a.root,a.owner,a.index)
    else:
        summarize(a.work,a.output)
