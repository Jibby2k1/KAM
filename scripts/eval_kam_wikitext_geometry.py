#!/usr/bin/env python3
"""Factor article boundaries and target stride for matched full WikiText readers."""

import argparse
from math import exp
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE, PROTOCOL as BASE, read_adapter, target_windows
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-wikitext-perplexity-window-geometry-v1"
WIDTH = 8192
MODES = (("stream", 1024), ("stream", 2048), ("article", 1024), ("article", 2048))
RUNS = ((0,"base-flash"),*((seed,arm) for seed in SEEDS for arm in ("kam","dot")))
VOCAB_BATCH = 256


def windows_by_article(offsets, stride):
    for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
        for left, begin, end in target_windows(stop-start,WIDTH,stride):
            yield start+left,start+begin,start+end


def freeze(work, parent):
    manifest = parent/"wikitext-manifest.json"
    spec = read(manifest)
    tokens = parent/"wikitext-tokens.json"
    payload = read(tokens)
    assert spec["protocol"] == BASE and spec["input_sha256"] == digest(tokens)
    groups = np.asarray(payload["articles"])
    lengths = np.bincount(groups)
    number = len(lengths)
    assert number == 62 and np.array_equal(groups,np.repeat(np.arange(number),lengths))
    assert int(lengths.sum()) == len(payload["tokens"]) == spec["token_count"] and min(lengths)>1
    offsets = [0,*np.cumsum(lengths).tolist()]
    active = set(range(1,offsets[-1]))-set(offsets[1:-1])
    for _,stride in MODES[2:]:
        observed = [x for _,a,b in windows_by_article(offsets,stride) for x in range(a,b)]
        assert len(observed)==len(active) and set(observed)==active
    write_json(work/"wikitext-geometry-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"parent_sha256":digest(manifest),
                "tokens_sha256":spec["input_sha256"],"offsets":offsets,"target_count":len(active),
                "modes":MODES,"width":WIDTH,"tokenizer_sha256":spec["tokenizer_sha256"],
                "checkpoints":{f"{seed}-{arm}":spec["checkpoint_lock"][f"{seed}-{arm}"] for seed,arm in RUNS}})


def score(work, parent, model_root, live, index):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    assert torch.cuda.get_device_name()==DEVICE
    manifest=work/"wikitext-geometry-manifest.json"
    spec=read(manifest)
    basis=parent/"wikitext-manifest.json"
    source=parent/"wikitext-tokens.json"
    assert spec["source_sha256"]==digest(Path(__file__)) and digest(basis)==spec["parent_sha256"]
    assert spec["tokens_sha256"]==digest(source) and spec["tokenizer_sha256"]==digest(model_root/"model"/"tokenizer.json")
    assert list(model_identity(model_root)[:2])==read(basis)["model"]
    offsets=spec["offsets"]
    tokens=torch.tensor(read(source)["tokens"],device="cuda")
    assert len(tokens)==offsets[-1]
    seed,arm=RUNS[index]
    pin=spec["checkpoints"][f"{seed}-{arm}"]
    model,_=load_registered_model(model_root)
    stack=read_adapter(model,model_root,live,seed,arm,pin)
    assert (stack is None)==(arm=="base-flash")
    lookup=parent/f"wikitext-ppl-{seed}-{arm}.json"
    replay=read(lookup)
    original=replay["results"][str(WIDTH)]
    assert replay["weights"]==pin and replay["manifest_sha256"]==digest(basis)
    scores={}
    order=MODES[index%len(MODES):]+MODES[:index%len(MODES)]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for grouping,stride in order:
            out=np.full(len(tokens),np.nan)
            plan=(target_windows(len(tokens),WIDTH,stride) if grouping=="stream"
                  else windows_by_article(offsets,stride))
            torch.cuda.synchronize()
            start=perf_counter()
            for left,begin,end in plan:
                inputs=tokens[left:end-1][None,:]
                labels=tokens[begin:end]
                assert end-left-1<=WIDTH and begin>left and len(labels)>0
                assert not np.isfinite(out[begin:end]).any()
                with mixed_precision():
                    state=model.model(input_ids=inputs,use_cache=False).last_hidden_state[0,-len(labels):]
                    losses=torch.cat([cross_entropy(model.lm_head(h).float(), y, reduction="none")
                                      for h,y in zip(state.split(VOCAB_BATCH),labels.split(VOCAB_BATCH),strict=True)])
                out[begin:end]=losses.cpu().numpy()
            elapsed=perf_counter()-start
            first=np.array(offsets[:-1])
            if grouping=="stream":
                assert np.isfinite(out[1:]).all()
            else:
                assert np.array_equal(np.flatnonzero(np.isnan(out)),first)
            primary=[float(out[a+1:b].sum()) for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
            assert len(primary)==len(offsets)-1 and np.isfinite(primary).all()
            full=float(out[1:].sum()) if grouping=="stream" else None
            key=f"{grouping}:{stride}"
            scores[key]={"nll_by_article":primary,"all_target_nll":full,"seconds":elapsed}
            print(seed,arm,key,elapsed,flush=True)
    expected=float(sum(original["article_nll_sums"]))
    actual=scores["stream:1024"]["all_target_nll"]
    max_replay=abs(actual-expected)/(len(tokens)-1)
    assert max_replay<=.00001,(actual,expected,max_replay)
    write_json(work/f"wikitext-geometry-{index}.json",
               {"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],"manifest_sha256":digest(manifest),
                "checkpoint":pin,"seed":seed,"arm":arm,"gpu":DEVICE,"torch":str(torch.__version__),
                "original_receipt_sha256":digest(lookup),"replay_nll_per_token_error":max_replay,"results":scores})


def summary(work, output):
    from eval_kam_live_policy_swap import estimate

    manifest=work/"wikitext-geometry-manifest.json"
    spec=read(manifest)
    assert spec["protocol"]==PROTOCOL and spec["source_sha256"]==digest(Path(__file__))
    counts=np.diff(spec["offsets"])-1
    assert int(counts.sum())==spec["target_count"]
    raw={manifest.stem:digest(manifest)}
    modes={f"{name}:{stride}":{} for name,stride in MODES}
    source_receipts={}
    replay=[]
    for index,(seed,arm) in enumerate(RUNS):
        path=work/f"wikitext-geometry-{index}.json"
        row=read(path)
        assert (row["seed"],row["arm"],row["gpu"],row["protocol"])==(seed,arm,DEVICE,PROTOCOL)
        assert row["checkpoint"]==spec["checkpoints"][f"{seed}-{arm}"] and row["manifest_sha256"]==digest(manifest)
        assert set(row["results"])==set(modes)
        for k,info in row["results"].items():
            a=np.asarray(info["nll_by_article"])
            assert a.shape==counts.shape and np.isfinite(a).all()
            modes[k].setdefault(arm,[]).append(a)
        raw[path.stem]=digest(path)
        source_receipts[f"{seed}-{arm}"]=row["original_receipt_sha256"]
        replay.append(row["replay_nll_per_token_error"])
    all_results, differences={},{}
    for mode,arms in modes.items():
        differences[mode]=np.stack(arms["kam"])-np.stack(arms["dot"])
        all_results[mode]={"ppl":{name:exp(float(np.stack(scores).mean(axis=0).sum()/counts.sum()))
                                  for name,scores in arms.items()},
                           "comparison":estimate(differences[mode],counts,exp_transform=True)}
    natural="stream:1024"
    matched="article:2048"
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"original_receipts":source_receipts,
                      "articles":len(counts),"targets":int(counts.sum()),"results":all_results,
                      "max_replay_nll_per_token_error":max(replay),
                      "difference_from_native":estimate(differences[matched]-differences[natural],counts,exp_transform=True)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="stage",required=True)
    for stage,fields in (("freeze",("work","parent")),("run",("work","parent","model","live")),
                         ("summary",("work","output"))):
        cmd=sub.add_parser(stage)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if stage=="run":
            cmd.add_argument("index",type=int,choices=range(len(RUNS)))
    a=parser.parse_args()
    if a.stage=="freeze":
        freeze(a.work,a.parent)
    elif a.stage=="run":
        score(a.work,a.parent,a.model,a.live,a.index)
    else:
        summary(a.work,a.output)
