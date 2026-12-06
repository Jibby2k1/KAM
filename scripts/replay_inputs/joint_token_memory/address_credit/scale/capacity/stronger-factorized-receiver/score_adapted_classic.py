"""Compare adapted receivers and the untouched reference on fixed classic items."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from bench_eval import task_summary
from fit_joint_stronger import ARMS, PASSES, SEEDS
from fit_stronger import read, sha, write
from stronger_receiver import StrongerReceiver
from visible_stronger import full_read, visible_cache, visible_states

TASKS=("lambada","hellaswag","arc_easy")
BATCH=4


def seal(root):
    input_meta=root/"classic_inputs"/"receipt.json"
    model=sha(root/"CHECKPOINT_VERIFIED.json")
    dose=sha(root/"CALIBRATED_DOSES.json")
    plan=sha(root/"STRONGER_JOINT.md")
    source=read(input_meta)
    assert source["model"]==model
    inputs={}
    baselines={}
    for task in TASKS:
        inputs[task]=sha(input_meta.parent/f"{task}.npz")
        assert inputs[task]==source["tasks"][task]["sha256"]
        receipt=root/"classic"/f"{task}.json"
        old=read(receipt)
        assert old["source"]==sha(input_meta) and old["model"]==model
        assert len(old["cases"]["short"]["scores"])==512
        baselines[task]=sha(receipt)
    fits={}
    for seed in SEEDS:
        folder=root/"joint"/str(seed)
        file=folder/"receipt.json"
        d=read(file)
        assert (d["seed"],d["checkpoint"],d["dose"],d["protocol"])==(seed,model,dose,plan)
        assert d["history"][-1]["epoch"]==PASSES
        assert d["history"][-1]["targets"]==262144
        weights={arm:sha(folder/f"{arm}-{PASSES}.pt") for arm in ARMS}
        assert weights==d["history"][-1]["weights"]
        fits[str(seed)]=dict(weights=weights,sha256=sha(file))
    write(root/"STRONGER_CLASSIC_SEAL.json",dict(model=model,calibration=dose,
           protocol=sha(root/"STRONGER_CLASSIC_ADAPTED.md"),inputs=inputs,native=baselines,fit=fits))


def predict(model, heads, raw, bank, left, y, use, dose, test_padding):
    state=visible_states(model,raw,left,256,bank.size(1))
    embed=model.get_input_embeddings()(raw)
    native=model.lm_head(state).float().log_softmax(-1)
    result={"native":native}
    for arm,head in heads.items():
        actual=head.adjust_states(state)
        lp=model.lm_head(actual).float().log_softmax(-1)
        if arm=="adapter_only":
            result[arm]=lp
            continue
        cache=visible_cache(head,raw,bank,actual,embed,left,dose["lexical"],dose["global_dose"])
        p=full_read(head.readout,lp,cache)
        assert bool((p[use]>0).all())
        torch.testing.assert_close(p[use].sum(-1),torch.ones_like(p[...,0][use]),atol=3e-6,rtol=0)
        result[arm]=p.log()
    if test_padding:
        pad=torch.arange(raw.size(1),device=raw.device)[None,:]<left[:,None]
        modified=torch.where(pad,(raw+11)%model.config.vocab_size,raw)
        alt=predict(model,heads,modified,bank,left,y,use,dose,False)
        for arm,logp in result.items():
            torch.testing.assert_close(alt[arm][use],logp[use],atol=3e-5,rtol=0)
    return result


@torch.inference_mode()
def score(root,task,seed):
    lock=root/"STRONGER_CLASSIC_SEAL.json"
    fixed=read(lock)
    assert fixed["protocol"]==sha(root/"STRONGER_CLASSIC_ADAPTED.md")
    assert fixed["model"]==sha(root/"CHECKPOINT_VERIFIED.json")
    dosepath=root/"CALIBRATED_DOSES.json"
    assert fixed["calibration"]==sha(dosepath)
    dose=read(dosepath)["matched"]
    inputs=root/"classic_inputs"/f"{task}.npz"
    assert sha(inputs)==fixed["inputs"][task]
    with np.load(inputs,allow_pickle=False) as f:
        data={k:f[k] for k in ("raw","start","count","bank","item","option","gold","length")}
    checkpoint=root/"checkpoint"
    assert all(sha(checkpoint/k)==v for k,v in read(root/"CHECKPOINT_VERIFIED.json")["files"].items())
    model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    folder=root/"joint"/str(seed)
    heads={}
    for arm in ARMS:
        ck=folder/f"{arm}-{PASSES}.pt"
        assert sha(ck)==fixed["fit"][str(seed)]["weights"][arm]
        h=StrongerReceiver(model.config.hidden_size,"mixture" if arm=="adapter_only" else arm,
                           seed,False).cuda().eval()
        h.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu"))
        heads[arm]=h
    prior=Path("/blue/uf-dsi/rvalle1/kam_pretrained_subword_utility_dec06_v1")
    tape=prior/"tape"/"validation.npz"
    addr=prior/"bank"/"validation.npy"
    assert sha(tape)==read(prior/"tape"/"receipt.json")["roles"]["validation"]["sha256"]
    assert sha(addr)==read(prior/"bank"/"receipt.json")["roles"]["validation"]["hash"]
    with np.load(tape,allow_pickle=False) as sample:
        seq=torch.as_tensor(sample["tokens"][:1].astype(np.int64),device="cuda")
    mem=torch.as_tensor(np.load(addr,allow_pickle=False,mmap_mode="r")[:1].astype(np.int64),device="cuda")
    left=torch.zeros(len(seq),device="cuda",dtype=torch.long)
    state=visible_states(model,seq,left,256,mem.size(1))
    emb=model.get_input_embeddings()(seq)
    truth=seq[:, -mem.size(1):]
    for arm in ("factorized","mixture"):
        head=heads[arm]
        adjusted=head.adjust_states(state)
        lp=model.lm_head(adjusted).float().log_softmax(-1)
        original=head.cache(seq,mem,adjusted,emb,lexical_dose=dose["lexical"],global_dose=dose["global_dose"])
        masked=visible_cache(head,seq,mem,adjusted,emb,left,dose["lexical"],dose["global_dose"])
        for k in ("new","old","valid","new_w","old_w"):
            torch.testing.assert_close(original[k],masked[k],rtol=0,atol=0)
        expect=head.readout(lp,original,truth)[0]
        actual=full_read(head.readout,lp,masked).gather(-1,truth[...,None]).squeeze(-1)
        torch.testing.assert_close(actual,expect,rtol=0,atol=1e-7)
    target=data["bank"].shape[1]
    raw={k:[] for k in ("native",*ARMS)}
    for i in range(0,len(data["raw"]),BATCH):
        sl=slice(i,i+BATCH)
        x,b,l,n=(torch.as_tensor(data[k][sl],device="cuda",dtype=torch.long)
                 for k in ("raw","bank","start","count"))
        y=x[:, -target:]
        use=torch.arange(target,device="cuda")[None,:]<n[:,None]
        out=predict(model,heads,x,b,l,y,use,dose,i==0)
        for arm,lp in out.items():
            score=lp.gather(-1,y[...,None]).squeeze(-1).double().masked_fill(~use,0).sum(-1)
            exact=((lp.argmax(-1)==y)|~use).all(-1)
            raw[arm].extend(zip(score.cpu().tolist(),exact.cpu().tolist(),strict=True))
    summary={a:task_summary(data,rows) for a,rows in raw.items()}
    ref=root/"classic"/f"{task}.json"
    assert sha(ref)==fixed["native"][task]
    seen=read(ref)["cases"]["short"]["scores"]
    keys=("exact_greedy",) if task=="lambada" else ("sum_choice","char_choice")
    assert all(v.keys()==seen.keys() for v in summary.values())
    for key in seen:
        for k in keys:
            assert summary["native"][key][k]==seen[key][k]
        np.testing.assert_allclose(summary["native"][key]["ll"],seen[key]["ll"],rtol=0,atol=1e-10)
    dest=root/"classic_adapted"
    dest.mkdir(exist_ok=True)
    write(dest/f"{task}-{seed}.json",dict(task=task,seed=seed,seal=sha(lock),
          arms=summary,code=sha(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--task",choices=TASKS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    if a.task is None:
        seal(a.root)
    else:
        score(a.root,a.task,a.seed)
