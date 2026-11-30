#!/usr/bin/env python3
"""Select a support temperature on PG-19 validation and test it cross-domain."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_fixed_support_ablation import DOMAINS, STRIDE, TARGETS, WIDTH
from eval_kam_wikitext_full import DEVICE, read_adapter
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-fixed-support-temperature-transfer-v1"
BETA = (.5,.75,1.,1.25,1.5,2.)
N = 32


def freeze(work,pg,ablation):
    path=pg/"scale-input-lock.json"
    source=read(path)
    val=pg/"validation.u32"
    original=source["partitions"]["validation"]
    assert digest(val)==original["sha256"]
    data=np.fromfile(val,dtype="<u4").reshape(-1,source["score_context"]+1)
    metadata=original["books"]
    assert len(data)==original["windows"]==sum(len(r["starts"]) for r in metadata)
    candidates=[]
    offset=0
    for book in metadata:
        ident=book["id"]
        n=len(book["starts"])
        if n:
            choice=int(stable(PROTOCOL+ident)[:8],16)%n
            candidates.append({"id":ident,"tokens":data[offset+choice,-(WIDTH+1):].tolist()})
        offset+=n
    examples=sorted(candidates,key=lambda r:stable(PROTOCOL+r["id"]))[:N]
    assert len(examples)==N and len({r["id"] for r in examples})==N
    for stage in ("train","test"):
        assert {r["id"] for r in examples}.isdisjoint(r["id"] for r in source["partitions"][stage]["books"])
    held=ablation/"support-ablation-manifest.json"
    target=read(held)
    assert source["tokenizer_sha256"]==target["tokenizer_sha256"]
    payload=work/"support-temperature-dev-inputs.json"
    write_json(payload,examples)
    write_json(work/"support-temperature-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"validation_source_sha256":digest(path),
                "validation_inputs_sha256":digest(payload),"beta":BETA,"model":target["model"],
                "tokenizer_sha256":target["tokenizer_sha256"],"target_manifest_sha256":digest(held),
                "pins":target["pins"],"dev_cases":[{"id":r["id"],"digest":keyed(r["tokens"])} for r in examples]})


def run(work,ablation,root,live,index,phase):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    lock=work/"support-temperature-manifest.json"
    spec=read(lock)
    assert spec["protocol"]==PROTOCOL and spec["source_sha256"]==digest(Path(__file__))
    assert spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert spec["model"]==list(model_identity(root)[:2]) and torch.cuda.get_device_name()==DEVICE
    dev=phase=="validation"
    selection_hash=None
    if dev:
        file=work/"support-temperature-dev-inputs.json"
        assert spec["validation_inputs_sha256"]==digest(file)
        panels={"pg19-validation":read(file)}
        groups={"pg19-validation":spec["dev_cases"]}
        beta=BETA[index:]+BETA[:index]
    else:
        selected=work/"support-temperature-selection.json"
        chosen=read(selected)
        assert chosen["protocol"]==PROTOCOL and chosen["manifest_sha256"]==digest(lock)
        assert chosen["beta"] in BETA
        selection_hash=digest(selected)
        holdout=ablation/"support-ablation-manifest.json"
        panel=read(holdout)
        assert digest(holdout)==spec["target_manifest_sha256"]
        payload=ablation/"support-ablation-inputs.json"
        assert digest(payload)==panel["inputs_sha256"]
        panels=read(payload)
        groups=panel["checks"]
        beta=tuple(dict.fromkeys((1.,chosen["beta"])))
        if index%2:
            beta=beta[::-1]

    seed=SEEDS[index]
    model,_=load_registered_model(root)
    stack=read_adapter(model,root,live,seed,"kam",spec["pins"][str(seed)])
    default=[module.router.temperature for module in stack.modules]
    assert default==[1.]*len(stack.modules)
    outcomes={}
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        for domain,examples in panels.items():
            assert [(r["id"],keyed(r["tokens"])) for r in examples]==[(r["id"],r["digest"]) for r in groups[domain]]
            sequence=torch.tensor([r["tokens"] for r in examples],device="cuda",dtype=torch.long)
            assert sequence.shape==(len(examples),WIDTH+1)
            data={}
            for scale in beta:
                for module in stack.modules:
                    module.router.temperature=1/scale
                losses=[]
                for tokens in sequence:
                    q, y=tokens[:-1][None,:],tokens[-TARGETS:]
                    hidden=model.model(input_ids=q,use_cache=False).last_hidden_state[0,-TARGETS:]
                    chunks=[cross_entropy(model.lm_head(h).float(),g,reduction="sum").double()
                            for h,g in zip(hidden.split(STRIDE),y.split(STRIDE),strict=True)]
                    losses.append(float(torch.stack(chunks).sum()))
                assert np.isfinite(losses).all()
                data[str(scale)]=losses
                print(seed,phase,domain,scale,len(losses),flush=True)
            outcomes[domain]=data
    write_json(work/f"support-temperature-{phase}-{index}.json",
               {"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],"manifest_sha256":digest(lock),
                "selection_sha256":selection_hash,"gpu":DEVICE,"seed":seed,"pin":spec["pins"][str(seed)],
                "rows":{domain:[x["id"] for x in material] for domain,material in panels.items()},"outcomes":outcomes})


def collect(work,phase,spec,lock_digest,selection_hash):
    records=[]
    for index,seed in enumerate(SEEDS):
        path=work/f"support-temperature-{phase}-{index}.json"
        data=read(path)
        assert (data["protocol"],data["gpu"],data["seed"],data["pin"])==(PROTOCOL,DEVICE,seed,spec["pins"][str(seed)])
        assert data["manifest_sha256"]==lock_digest and data["selection_sha256"]==selection_hash
        records.append((path,data))
    return records


def choose(work):
    lock=work/"support-temperature-manifest.json"
    spec=read(lock)
    expected=digest(lock)
    assert spec["source_sha256"]==digest(Path(__file__))
    records=collect(work,"validation",spec,expected,None)
    assert all(d["rows"]["pg19-validation"]==[r["id"] for r in spec["dev_cases"]] for _,d in records)
    means={}
    for scale in BETA:
        raw=np.array([d["outcomes"]["pg19-validation"][str(scale)] for _,d in records])
        assert raw.shape==(len(SEEDS),N) and np.isfinite(raw).all()
        means[scale]=float(raw.mean()/TARGETS)
    winner=min(BETA,key=lambda x:(means[x],abs(x-1),x))
    write_json(work/"support-temperature-selection.json",
               {"protocol":PROTOCOL,"manifest_sha256":expected,"dev_sha256":{p.stem:digest(p) for p,_ in records},
                "mean_nll":means,"beta":winner})


def summary(work,ablation,output):
    from eval_kam_live_policy_swap import estimate

    lock=work/"support-temperature-manifest.json"
    spec=read(lock)
    selected=work/"support-temperature-selection.json"
    chosen=read(selected)
    assert spec["source_sha256"]==digest(Path(__file__)) and chosen["manifest_sha256"]==digest(lock)
    assert spec["target_manifest_sha256"]==digest(ablation/"support-ablation-manifest.json")
    target=read(ablation/"support-ablation-manifest.json")
    records=collect(work,"test",spec,digest(lock),digest(selected))
    raw={lock.stem:digest(lock),selected.stem:digest(selected),**chosen["dev_sha256"]}
    raw.update({p.stem:digest(p) for p,_ in records})
    cells={}
    for domain in DOMAINS:
        baseline=[]
        calibrated=[]
        for _,row in records:
            assert row["rows"][domain]==[r["id"] for r in target["checks"][domain]]
            scores=row["outcomes"][domain]
            baseline.append(scores["1.0"])
            calibrated.append(scores[str(chosen["beta"])])
        a,b=map(np.asarray,(baseline,calibrated))
        assert a.shape==b.shape==(len(SEEDS),26) and np.isfinite(a+b).all()
        change=estimate(b-a,np.full(a.shape[-1],TARGETS),exp_transform=True)
        cells[domain]={"before":float(np.exp(a.mean()/TARGETS)),"after":float(np.exp(b.mean()/TARGETS)),
                       "difference":change,"gate":change["mean"]<=-.01 and change["paired95"][1]<0 and sum(
                           v<0 for v in change["seeds"])>=2}
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"selection":chosen,"reports":cells,
                       "gate":all(x["gate"] for x in cells.values())})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    for mode,fields in (("freeze",("work","pg","ablation")),("choose",("work",)),
                        ("validation",("work","ablation","root","live")),("test",("work","ablation","root","live")),
                        ("summary",("work","ablation","output"))):
        c=sub.add_parser(mode)
        for name in fields:c.add_argument(name,type=Path)
        if mode in ("validation","test"):c.add_argument("index",type=int,choices=range(len(SEEDS)))
    a=p.parse_args()
    if a.stage=="freeze":freeze(a.work,a.pg,a.ablation)
    elif a.stage=="choose":choose(a.work)
    elif a.stage=="summary":summary(a.work,a.ablation,a.output)
    else:run(a.work,a.ablation,a.root,a.live,a.index,a.stage)
