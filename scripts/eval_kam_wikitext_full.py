#!/usr/bin/env python3
"""Score each next token once in the complete WikiText-103 raw test split."""

import argparse
from contextlib import nullcontext
from math import exp, expm1, fsum
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from kam_adapter_preservation import LLAMA_ID, LLAMA_REVISION, LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-wikitext103-full-strided-ppl-v1"
RELEASE = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
CONTEXTS = (4096,8192)
STRIDE = 1024
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
RESIDUAL_ARMS = ("kam","dot")
LIVE_ARMS = ("soft-linear","top4-linear","top4-protected")
ARMS = (*RESIDUAL_ARMS,*LIVE_ARMS)
RUNS = ((0,"base-flash"),(0,"base-protected"),*((seed,arm) for seed in SEEDS for arm in ARMS))
STEP = 256
HEAD = re.compile(r"= [^=\s][^=]* =")


def checkpoint_files(root, live, seed, arm):
    if arm.startswith("base-"):
        return None,None
    if arm in RESIDUAL_ARMS:
        name = key(seed,LOW_RATE_KL_RECIPE,arm)
        return root/f"adapter-{name}.pt",root/f"train-{name}.json"
    name = f"{seed}-{'top4-linear' if arm=='top4-protected' else arm}"
    return live/f"adapter-{name}-{STEP}.pt",live/f"train-{name}.json"


def receipt_sha(receipt, seed, arm):
    if arm in RESIDUAL_ARMS:
        assert (receipt["model"],receipt["revision"],receipt["seed"],receipt["arm"],receipt["recipe"]) == (
            LLAMA_ID,LLAMA_REVISION,seed,arm,LOW_RATE_KL_RECIPE)
        assert receipt["kl_weight"]==.5 and receipt["peak_lr"]==.00008
        return receipt["adapter_sha256"]
    assert receipt["identity"]["seed"]==seed
    assert receipt["identity"]["arm"]==("top4-linear" if arm=="top4-protected" else arm)
    assert receipt["history"][-1]["step"]==STEP
    return receipt["history"][-1]["adapter_sha256"]


def freeze(work, tokenizer_root, trained_root, live_root):
    from bisect import bisect_right
    from itertools import accumulate

    import pyarrow.parquet as pq
    from prepare_kam_long_sparse import load_locked_tokenizer

    raw = work/"wikitext103-test.parquet"
    assert digest(raw)==RELEASE
    source = pq.read_table(raw,columns=["text"]).column("text").to_pylist()
    assert len(source)==4358
    heading = [n for n,text in enumerate(source) if HEAD.fullmatch(text.strip())]
    assert len(heading)==62
    begins = list(accumulate((0,*(len(s)+2 for s in source))))
    stream = "\n\n".join(source)
    assert len(stream)==begins[-1]-2
    offsets = [begins[i] for i in heading]
    tokenizer, token_file = load_locked_tokenizer(tokenizer_root)
    encoding = tokenizer(stream,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
    tokens = encoding["input_ids"]
    articles = [max(0,bisect_right(offsets,start)-1) for start,_ in encoding["offset_mapping"]]
    assert len(tokens)==len(articles)>200000 and len(set(articles))==len(heading)
    counts = np.bincount(articles[1:],minlength=len(heading)).tolist()
    assert sum(counts)==len(tokens)-1
    weights = {}
    for seed,arm in RUNS:
        _, train = checkpoint_files(trained_root,live_root,seed,arm)
        weights[f"{seed}-{arm}"] = None if train is None else {
            "receipt_sha256":digest(train),"checkpoint_sha256":receipt_sha(read(train),seed,arm)}
    for seed in SEEDS:
        _, k = checkpoint_files(trained_root,live_root,seed,"kam")
        _, d = checkpoint_files(trained_root,live_root,seed,"dot")
        matched = [read(p) for p in (k,d)]
        assert all(matched[0][field]==matched[1][field] for field in (
            "new_trainable_parameters","train_tokens","exposure_sha256","token_manifest_sha256"))
        _, k = checkpoint_files(trained_root,live_root,seed,"top4-linear")
        _, d = checkpoint_files(trained_root,live_root,seed,"soft-linear")
        matched = [read(p)["identity"] for p in (k,d)]
        assert all(matched[0][field]==matched[1][field] for field in (
            "parameters","tokens_per_step","exposure_sha256","initial_sha256","protocol_sha256"))
    data = work/"wikitext-tokens.json"
    write_json(data,{"tokens":tokens,"articles":articles})
    write_json(work/"wikitext-manifest.json",{"protocol":PROTOCOL,"publisher_sha256":RELEASE,"rows":len(source),
        "stream_sha256":stable(stream),"tokenizer_sha256":digest(token_file),"input_sha256":digest(data),
        "token_count":len(tokens),"score_count":len(tokens)-1,"stride":STRIDE,"contexts":CONTEXTS,
        "article_score_counts":counts,"article_heading_sha256":[stable(source[i]) for i in heading],
        "checkpoint_lock":weights,"runs":RUNS,"model":[LLAMA_ID,LLAMA_REVISION]})


def target_windows(n, context, step):
    assert n>1 and 0<step<=context
    for begin in range(1,n,step):
        stop = min(begin+step,n)
        yield (max(0,stop-1-context),begin,stop)


def read_adapter(model, root, live, seed, arm, pinned):
    import torch

    from eval_kam_long_sparse import InferenceStack
    from kam_adapter_preservation import layers_for
    from kam_pretrained_adapters import AdapterStack

    artifact, train = checkpoint_files(root,live,seed,arm)
    if artifact is None:
        assert pinned is None
        return None
    assert pinned["receipt_sha256"]==digest(train)
    assert pinned["checkpoint_sha256"]==digest(artifact)
    state = torch.load(artifact,map_location="cpu",weights_only=True)
    ident = state["identity"]
    assert ident["seed"]==seed
    if arm in RESIDUAL_ARMS:
        assert ident["arm"]==arm and ident["recipe"]==LOW_RATE_KL_RECIPE
        stack = AdapterStack(model,arm,seed=seed,layers=layers_for(model))
    else:
        kind = "top4-linear" if arm=="top4-protected" else arm
        assert ident["arm"]==kind and state["step"]==STEP
        stack = InferenceStack(model,seed,kind)
        stack.backend("explicit")
    stack.context(None,False)
    stack.modules.load_state_dict(state["adapter"])
    stack.modules.eval()
    return stack


def run(work, root, live, index, *, pilot=False):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_backbone_shortlist import BackboneAttention
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    device = torch.cuda.get_device_name()
    assert device==DEVICE
    mark,data = work/"wikitext-manifest.json",work/"wikitext-tokens.json"
    frozen = read(mark)
    assert (frozen["protocol"],frozen["input_sha256"])==(PROTOCOL,digest(data))
    assert tuple(frozen["contexts"])==CONTEXTS and frozen["stride"]==STRIDE
    assert digest(root/"model"/"tokenizer.json")==frozen["tokenizer_sha256"]
    assert list(model_identity(root)[:2])==frozen["model"]
    file = work/"wikitext-gpu-pilot.json"
    if not pilot:
        gate = read(file)
        assert gate["manifest_sha256"]==digest(mark) and gate["source_sha256"]==digest(Path(__file__))
        assert gate["audit"]["max_loss_formula_delta"]<=.00002 and gate["audit"]["finite"]
    packet = read(data)
    n = len(packet["tokens"])
    articles = np.asarray(packet["articles"])
    assert n==len(articles)==frozen["token_count"]
    if pilot:
        index = RUNS.index((SEEDS[0],"top4-linear"))
    seed,arm = RUNS[index]
    pinned = frozen["checkpoint_lock"][f"{seed}-{arm}"]
    model,_ = load_registered_model(root)
    stack = read_adapter(model,root,live,seed,arm,pinned)
    per_size = len(frozen["article_score_counts"])
    policy = BackboneAttention(model)
    policy.keep_first = True
    policy.layers(32)
    protected = arm.endswith("protected")

    def loss(model_input, expected):
        length = expected.shape[0]
        with mixed_precision():
            hidden = model.model(input_ids=model_input,use_cache=False).last_hidden_state[0,-length:]
            score = torch.cat([F.cross_entropy(model.lm_head(part).float(),ref,reduction="none")
                               for part,ref in zip(hidden.split(256),expected.split(256),strict=True)])
        return score

    results = {}
    audit = None
    with torch.inference_mode(), (policy.installed() if protected else sdpa_kernel(SDPBackend.FLASH_ATTENTION)):
        if pilot:
            fixed = torch.arange(113,113+513,device="cuda").reshape(1,-1)
            torch.cuda.synchronize()
            a = loss(fixed[:,:-1],fixed[0,1:])
            with mixed_precision():
                hidden = model.model(input_ids=fixed[:,:-1],use_cache=False).last_hidden_state[0]
                known = []
                for part, labels in zip(hidden.split(256),fixed[0,1:].split(256),strict=True):
                    logits = model.lm_head(part).float()
                    known.append(logits.logsumexp(-1)-logits.gather(-1,labels[:,None]).squeeze(-1))
            b = torch.cat(known)
            formula = float((a-b).abs().max())
            assert formula<=.00002, formula
            stack.backend("sparse")
            faster = loss(fixed[:,:-1],fixed[0,1:])
            assert all(torch.isfinite(x).all() for x in (a,b,faster))
            audit = {"max_loss_formula_delta":formula,"max_sparse_backend_delta":float((a-faster).abs().max()),
                     "mean_sparse_backend_delta":float((faster-a).mean()),"finite":True,"targets":int(a.numel())}
        else:
            tokens = torch.tensor(packet["tokens"],dtype=torch.long,device="cuda")
            for width in CONTEXTS:
                article_loss = np.zeros(per_size)
                counts = np.zeros(per_size,dtype=np.int64)
                timings, allocation, windows = [], [], []
                for i,(start,begin,stop) in enumerate(target_windows(n,width,STRIDE)):
                    model_input = tokens[start:stop-1].reshape(1,-1)
                    expected = tokens[begin:stop]
                    assert start<=begin-1<stop-1 and 0<len(expected)<=len(model_input[0])<=width
                    if i==0:
                        assert torch.isfinite(loss(model_input,expected)).all()
                    torch.cuda.synchronize()
                    baseline = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    began = perf_counter()
                    individual = loss(model_input,expected).tolist()
                    timings.append(1000*(perf_counter()-began))
                    allocation.append(torch.cuda.max_memory_allocated()-baseline)
                    assert len(individual)==stop-begin and all(np.isfinite(individual))
                    idx = articles[begin:stop]
                    article_loss += np.bincount(idx,weights=individual,minlength=per_size)
                    counts += np.bincount(idx,minlength=per_size)
                    windows.append([start,begin,stop])
                assert counts.tolist()==frozen["article_score_counts"]
                assert windows[0][1]==1 and windows[-1][2]==n and all(
                    a[2]==b[1] for a,b in zip(windows[:-1],windows[1:],strict=True))
                results[str(width)] = {"article_nll_sums":article_loss.tolist(),"evaluated":int(counts.sum()),
                    "window_plan_sha256":keyed(windows),"timing_ms":timings,"peak_bytes":allocation}
    if not pilot:
        file = work/f"wikitext-ppl-{seed}-{arm}.json"
    write_json(file,{"protocol":PROTOCOL,"index":index,"gpu":device,"seed":seed,"arm":arm,
        "weights":pinned,"source_sha256":digest(Path(__file__)),"manifest_sha256":digest(mark),
        "audit":audit,"versions":{"torch":str(torch.__version__),"cuda":torch.version.cuda},"results":results})


def summary(work):
    mark = work/"wikitext-manifest.json"
    frozen = read(mark)
    pilot = work/"wikitext-gpu-pilot.json"
    gate = read(pilot)
    assert gate["manifest_sha256"]==digest(mark) and gate["audit"]["finite"]
    assert gate["audit"]["max_loss_formula_delta"]<=.00002
    counts = np.asarray(frozen["article_score_counts"],dtype=np.int64)
    draws = np.random.default_rng(733553).integers(len(counts),size=(10000,len(counts)))
    bundle = {mark.stem:digest(mark),pilot.stem:digest(pilot)}
    entries = {}
    for index,(seed,arm) in enumerate(RUNS):
        path = work/f"wikitext-ppl-{seed}-{arm}.json"
        info = read(path)
        assert (info["protocol"],info["index"],info["seed"],info["arm"],info["gpu"])==(PROTOCOL,index,seed,arm,DEVICE)
        assert info["manifest_sha256"]==digest(mark) and info["source_sha256"]==gate["source_sha256"]
        assert info["versions"]==gate["versions"] and info["weights"]==frozen["checkpoint_lock"][f"{seed}-{arm}"]
        entries[seed,arm]=info["results"]
        bundle[path.stem]=digest(path)

    def bounds(delta):
        distribution = np.expm1(delta[draws].sum(axis=1)/counts[draws].sum(axis=1))
        return {"relative_ppl":float(np.expm1(delta.sum()/counts.sum())),
                "document_bootstrap95":np.quantile(distribution,(.025,.975)).tolist()}

    results={}
    for width in map(str,CONTEXTS):
        cells,data = {},{}
        plans = set()
        for arm in ("base-flash","base-protected",*ARMS):
            seeds=(0,) if arm.startswith("base-") else SEEDS
            packets=[entries[seed,arm][width] for seed in seeds]
            plans.update(p["window_plan_sha256"] for p in packets)
            assert all(p["evaluated"]==frozen["score_count"] for p in packets)
            totals=np.array([p["article_nll_sums"] for p in packets])
            assert totals.shape==(len(seeds),len(counts)) and np.isfinite(totals).all()
            per_seed=[fsum(r)/int(counts.sum()) for r in totals]
            # Use a model-matched late window sample to summarize standalone timing.
            times=np.array([p["timing_ms"][8:] for p in packets])
            peaks=np.array([p["peak_bytes"][8:] for p in packets])
            data[arm]=totals
            cells[arm]={"negative_log_likelihood":float(np.mean(per_seed)),
                "geometric_mean_ppl":exp(float(np.mean(per_seed))),"ppl_by_seed":[exp(v) for v in per_seed],
                "late_window_time_p50_p95_ms":np.quantile(times,(.5,.95)).tolist(),
                "late_window_peak_p50_bytes":float(np.median(peaks))}
        assert len(plans)==1
        pairs=(("kam","dot"),("top4-linear","soft-linear"),("top4-protected","top4-linear"),
               ("base-protected","base-flash"),("dot","base-flash"),("top4-linear","base-flash"))
        comparisons={}
        for left,right in pairs:
            delta=data[left]-data[right]
            changes=[expm1(fsum(row)/int(counts.sum())) for row in delta]
            comparisons[f"{left}-vs-{right}"]=bounds(delta.mean(axis=0))|{"by_seed":changes}
        results[width]={"cells":cells,"comparisons":comparisons,"window_plan_sha256":plans.pop()}
    for arm in ("base-flash","base-protected",*ARMS):
        a=results["4096"]["cells"][arm]["negative_log_likelihood"]
        b=results["8192"]["cells"][arm]["negative_log_likelihood"]
        results["8192"]["cells"][arm]["relative_ppl_to_4k"]=expm1(b-a)
    primary=results["8192"]["comparisons"]["top4-linear-vs-soft-linear"]
    return {"protocol":PROTOCOL,"raw_sha256":bundle,"manifest_sha256":digest(mark),
        "score_count":frozen["score_count"],"articles":len(counts),"results":results,
        "gate":{"top4_noninferiority":primary["document_bootstrap95"][1]<=.01,
                "top4_perplexity_win":primary["relative_ppl"]<=-.01 and primary["document_bootstrap95"][1]<0
                                     and sum(v<0 for v in primary["by_seed"])>=2}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="mode",required=True)
    for mode,fields in (("freeze",("work","tokenizer","root","live")),("run",("work","root","live")),
                        ("summary",("work","output"))):
        cmd=stages.add_parser(mode)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if mode=="run":
            cmd.add_argument("--index",type=int,choices=range(len(RUNS)),default=0)
            cmd.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    if args.mode=="freeze":
        freeze(args.work,args.tokenizer,args.root,args.live)
    elif args.mode=="run":
        run(args.work,args.root,args.live,args.index,pilot=args.pilot)
    else:
        write_json(args.output,summary(args.work))
