#!/usr/bin/env python3
"""Reproduce large per-token reuse errors and locate their first visible stage."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from audit_kam_govreport_prefill_shape import measure
from benchmark_kam_shared_perplexity_prefix import ARMS, CONTEXTS, VOCAB_BATCH, coalesce, requests
from eval_kam_wikitext_full import DEVICE, read_adapter
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-govreport-ragged-shape-replay-v1"
N = 6
ALIGNMENT = 256


def freeze(work,data,parent):
    path=data/"govreport-ppl-manifest.json"
    throughput=parent/"ppl-prefix-manifest.json"
    previous=parent/"ppl-prefix-summary.json"
    corpus,plan,original=map(read,(path,throughput,previous))
    assert plan["parent_sha256"]==digest(path) and original["raw_sha256"][throughput.stem]==digest(throughput)
    by_id={}
    for index,(_,arm) in enumerate(ARMS):
        file=parent/f"ppl-prefix-reader-{index}.json"
        assert original["raw_sha256"][file.stem]==digest(file)
        for item in read(file)["docs"]:
            worst=max(max(r["shared-prefill"]["max_abs_delta_nll"]) for r in item["repeat"])
            by_id.setdefault(item["id"],{})[arm]=worst
    existing={r["id"]:r for r in corpus["reports"]}
    selected=sorted(by_id,key=lambda ident:(-max(by_id[ident].values()),ident))[:N]
    assert all(max(by_id[ident].values())>=.2 for ident in selected)
    records=[{**existing[ident],"original_worst":by_id[ident]} for ident in selected]
    write_json(work/"ragged-prefill-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"govreport_sha256":digest(path),
                "parent_summary_sha256":digest(previous),"reports":records,"padding_multiple":ALIGNMENT})


def install_capture(model,row):
    values,handles={},[]
    def callback(label,pre):
        def capture(_module,args,result=None):
            x=args[0] if pre else result
            x=x[0] if isinstance(x,tuple) else x
            values[label]=x[0,row].clone()
        return capture
    for i,layer in enumerate(model.model.layers):
        attn=layer.self_attn
        nodes=((layer.input_layernorm,"input",True),(layer.input_layernorm,"rms",False),
               (attn.q_proj,"query",False),(attn.k_proj,"key",False),(attn.v_proj,"value",False),
               (attn.o_proj,"attention",True),(attn.o_proj,"attention-projection",False),
               (layer,"layer-output",False))
        for module,label,pre in nodes:
            hook=callback(f"{i:02d}/{label}",pre)
            handles.append(module.register_forward_pre_hook(hook) if pre else module.register_forward_hook(hook))
    return values,handles


def run(work,data,root,live,index):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    path=work/"ragged-prefill-manifest.json"
    plan=read(path)
    corpus=data/"govreport-ppl-manifest.json"
    pin=read(corpus)
    token_file=data/"govreport-tokens.u32"
    assert plan["protocol"]==PROTOCOL and plan["source_sha256"]==digest(Path(__file__))
    assert plan["govreport_sha256"]==digest(corpus) and digest(token_file)==pin["inputs_sha256"]
    assert torch.cuda.get_device_name()==DEVICE and pin["model"]==list(model_identity(root)[:2])
    seed,arm=ARMS[index]
    model,codec=load_registered_model(root)
    locked=pin["checkpoint_lock"][f"{seed}-{arm}"]
    _stack=read_adapter(model,root,live,seed,arm,locked)
    source=np.fromfile(token_file,dtype="<u4")

    def hidden(ids):
        return model.model(input_ids=ids[None,:],use_cache=False).last_hidden_state[0]

    def tokens_for(tape,left,end):
        return tape[left:end-1]

    def nll(h,labels):
        return torch.cat([cross_entropy(model.lm_head(x).float(),y,reduction="none")
                          for x,y in zip(h.split(VOCAB_BATCH),labels.split(VOCAB_BATCH),strict=True)])

    results=[]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        for doc in plan["reports"]:
            start,end=doc["start"],doc["start"]+doc["tokens"]
            tape=torch.from_numpy(source[start:end].astype(np.int64)).cuda()
            rows=[]
            for left,group in coalesce(requests(len(tape),CONTEXTS)).items():
                final=max(row[3] for row in group)
                if all(row[3]==final for row in group):
                    continue
                longer=tokens_for(tape,left,final)
                wide=hidden(longer)
                padded_width=((len(longer)+ALIGNMENT-1)//ALIGNMENT)*ALIGNMENT
                if padded_width==len(longer):
                    rounded=wide
                else:
                    tail=torch.full((padded_width-len(longer),),codec.eos_token_id,dtype=longer.dtype,device=longer.device)
                    rounded=hidden(torch.cat((longer,tail)))
                assert len(longer)<=padded_width<=max(CONTEXTS)
                natives={}
                for width,origin,first,stop in group:
                    assert left==origin
                    if stop==final:
                        continue
                    short=tokens_for(tape,left,stop)
                    if stop not in natives:
                        natives[stop]=hidden(short)
                    active=slice(first-left-1,stop-left-1)
                    gold=tape[first:stop]
                    baseline=nll(natives[stop][active],gold)
                    merged=nll(wide[active],gold)
                    padded=nll(rounded[active],gold)
                    distance=(merged-baseline).abs()
                    worst=int(distance.argmax())
                    rows.append({"left":left,"first":first,"short_stop":stop,"long_stop":final,"cap":width,
                                 "short_width":len(short),"long_width":len(longer),"rounded_width":padded_width,
                                 "token":first+worst,"short_vs_long":measure(baseline,merged),
                                 "short_vs_rounded":measure(baseline,padded),"long_vs_rounded":measure(merged,padded)})
            assert rows
            worst=max(rows,key=lambda r:r["short_vs_long"]["max"])
            left=worst["left"]
            row=worst["token"]-left-1
            tracked,handles=install_capture(model,row)
            traces=[]
            try:
                for stop in (worst["short_stop"],worst["long_stop"]):
                    tracked.clear()
                    hidden(tokens_for(tape,left,stop))
                    traces.append(dict(tracked))
            finally:
                for handle in handles:
                    handle.remove()
            a,b=traces
            assert len(a)==len(b)==len(handles)
            differences={label:measure(a[label],b[label]) for label in a}
            first=next((label for label,v in differences.items() if v["max"]>0),None)
            results.append({"id":doc["id"],"expected_max":doc["original_worst"][arm],"rows":rows,
                            "worst_widths":[worst["short_width"],worst["long_width"]],
                            "reproduced_max":worst["short_vs_long"]["max"],
                            "max_target_stage":first,"trace":differences})
            print(arm,doc["id"],worst["short_width"],worst["long_width"],worst["short_vs_long"]["max"],first,flush=True)
    write_json(work/f"ragged-prefill-reader-{index}.json",
               {"protocol":PROTOCOL,"source_sha256":plan["source_sha256"],"manifest_sha256":digest(path),
                "gpu":DEVICE,"seed":seed,"arm":arm,"checkpoint":locked,"results":results})


def summary(work,output):
    manifest=work/"ragged-prefill-manifest.json"
    plan=read(manifest)
    assert plan["protocol"]==PROTOCOL and plan["source_sha256"]==digest(Path(__file__))
    signed={manifest.stem:digest(manifest)}
    arms={}
    for i,(seed,arm) in enumerate(ARMS):
        path=work/f"ragged-prefill-reader-{i}.json"
        data=read(path)
        assert (data["protocol"],data["gpu"],data["seed"],data["arm"])==(PROTOCOL,DEVICE,seed,arm)
        assert data["manifest_sha256"]==digest(manifest) and data["source_sha256"]==plan["source_sha256"]
        assert [r["id"] for r in data["results"]]==[r["id"] for r in plan["reports"]]
        rows=[r for case in data["results"] for r in case["rows"]]
        dirty=[r for r in rows if r["short_vs_long"]["max"]>0]
        effect=[r["short_vs_rounded"]["max"]-r["short_vs_long"]["max"] for r in rows if r["long_width"]!=r["rounded_width"]]
        arms[arm]={"replayed_cases":len(data["results"]),"tested_pairs":len(rows),
                   "widths_with_error":dict(Counter(f'{r["short_width"]}->{r["long_width"]}' for r in dirty)),
                   "worst_cases":[{k:r[k] for k in ("id","expected_max","reproduced_max","max_target_stage","worst_widths")}
                                  for r in data["results"]],
                   "rounding_pairs":len(effect),"rounding_reduced_max":sum(x<0 for x in effect),
                   "rounding_raised_max":sum(x>0 for x in effect)}
        signed[path.stem]=digest(path)
    write_json(output,{"protocol":PROTOCOL,"report_count":N,"raw_sha256":signed,"arms":arms})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    for stage,fields in (("freeze",("work","data","parent")),("run",("work","data","root","live")),
                         ("summary",("work","output"))):
        command=sub.add_parser(stage)
        for name in fields:command.add_argument(name,type=Path)
        if stage=="run":command.add_argument("index",type=int,choices=range(len(ARMS)))
    a=p.parse_args()
    if a.stage=="freeze":freeze(a.work,a.data,a.parent)
    elif a.stage=="run":run(a.work,a.data,a.root,a.live,a.index)
    else:summary(a.work,a.output)
