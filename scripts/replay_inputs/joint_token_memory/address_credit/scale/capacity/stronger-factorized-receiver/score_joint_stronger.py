"""Score the preregistered stronger continuations only after sealing their checkpoints."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from capture_stronger import compact
from diagnose_stronger import decomposition
from fit_joint_stronger import ARMS, BATCH, PASSES, SEEDS
from fit_stronger import read, sha, write
from stronger_receiver import StrongerReceiver, native_states

ROLES = {"web":(512,65536),"policy":(12,12288)}


def seal(root):
    dose = sha(root/"CALIBRATED_DOSES.json")
    spec = sha(root/"STRONGER_JOINT.md")
    model = sha(root/"CHECKPOINT_VERIFIED.json")
    runs = {}
    for seed in SEEDS:
        directory = root/"joint"/str(seed)
        file = directory/"receipt.json"
        receipt = read(file)
        assert (receipt["seed"],receipt["dose"],receipt["protocol"],receipt["checkpoint"])==(seed,dose,spec,model)
        assert receipt["params"]["factorized"]==receipt["params"]["mixture"]==327696
        assert receipt["code"]==sha(root/"fit_joint_stronger.py")
        assert [x["epoch"] for x in receipt["history"]]==[0,1,2]
        for row in receipt["history"]:
            assert row["targets"]==row["epoch"]*131072
            for arm,check in row["weights"].items():
                assert sha(directory/f"{arm}-{row['epoch']}.pt")==check
        runs[str(seed)] = dict(receipt=sha(file),final=receipt["history"][-1]["weights"])
    head = read(root/"fresh"/"tape"/"receipt.json")
    assert head["tokenizer"]==read(root/"CHECKPOINT_VERIFIED.json")["files"]["tokenizer.json"]
    write(root/"STRONGER_JOINT_SEAL.json",dict(protocol=spec,model=model,dose=dose,runs=runs,
          tape=sha(root/"fresh"/"tape"/"receipt.json"),bank=sha(root/"fresh"/"bank"/"receipt.json")))


def target_nll(lp, y):
    return -lp.gather(-1,y[..., None]).squeeze(-1).double()


@torch.inference_mode()
def score(root, role, seed):
    locked = root/"STRONGER_JOINT_SEAL.json"
    fixed = read(locked)
    fresh = root/"fresh"
    tape, bank = fresh/"tape",fresh/"bank"
    tr, br = read(tape/"receipt.json"),read(bank/"receipt.json")
    assert fixed["tape"]==sha(tape/"receipt.json")==br["tape"]
    assert fixed["bank"]==sha(bank/"receipt.json")
    source, mem = tape/f"{role}.npz",bank/f"{role}.npy"
    assert sha(source)==tr["roles"][role]["sha256"] and sha(mem)==br["roles"][role]["hash"]
    assert fixed["model"]==sha(root/"CHECKPOINT_VERIFIED.json")
    assert fixed["dose"]==sha(root/"CALIBRATED_DOSES.json")
    assert fixed["protocol"]==sha(root/"STRONGER_JOINT.md")
    cert = read(root/"CHECKPOINT_VERIFIED.json")
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    dose = read(root/"CALIBRATED_DOSES.json")
    with np.load(source,allow_pickle=False) as array:
        text,groups = array["tokens"],array["hosts"]
    addresses = np.load(mem,allow_pickle=False,mmap_mode="r")
    assert (len(set(groups)),addresses.shape[0]*addresses.shape[1])==ROLES[role]
    device=torch.device("cuda")
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    models={}
    saved=fixed["runs"][str(seed)]["final"]
    for arm in ARMS:
        pipe=StrongerReceiver(model.config.hidden_size,"mixture" if arm=="adapter_only" else arm,
                              seed,False).to(device).eval()
        path=root/"joint"/str(seed)/f"{arm}-{PASSES}.pt"
        assert sha(path)==saved[arm]
        pipe.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        models[arm]=pipe
    outcome=defaultdict(lambda:defaultdict(float))
    for i in range(0,len(text),BATCH):
        x=torch.as_tensor(text[i:i+BATCH].astype(np.int64),device=device)
        b=torch.as_tensor(addresses[i:i+BATCH].astype(np.int64),device=device)
        n=b.size(1)
        y=x[:, -n:]
        shared=native_states(model,x,256,n)
        emb=model.get_input_embeddings()(x)
        native=model.lm_head(shared).float().log_softmax(-1)
        native_nll=target_nll(native,y)
        full=model.lm_head(native_states(model,x,x.size(1)-1,n)).float().log_softmax(-1)
        fields={"n":torch.ones_like(native_nll),"native":native_nll,"full":target_nll(full,y)}
        times=torch.arange(x.size(1)-n,x.size(1),device=device)[:,None]
        positions=torch.arange(1,x.size(1)-1,device=device)[None,:]
        available=((positions<times)&(x[:,None,1:-1]==y[...,None])).any(-1)
        for arm,head in models.items():
            state=head.adjust_states(shared)
            lp=model.lm_head(state).float().log_softmax(-1)
            if arm=="adapter_only":
                fields[arm]=target_nll(lp,y)
                continue
            info=head.cache(x,b,state,emb,lexical_dose=dose["matched"]["lexical"],
                            global_dose=dose["matched"]["global_dose"])
            rows=compact(lp,info,y)
            rows["old"],rows["new"]=rows["old"].long(),rows["new"].long()
            _,_,hit,nll,event,conditional=decomposition(head.readout,rows,dose["matched"],arm)
            fields.update({arm:nll,f"{arm}_event":event,f"{arm}_conditional":conditional,
                           f"{arm}_hit":hit})
            if arm=="factorized":
                old=(info["old"]==y[...,None])&info["valid"]
                l=dose["lexical"]["lexical"]*info["valid"].any(-1)
                fields["lexical"]=-((1-l)*native_nll.neg().exp()+l*(info["old_w"]*old).sum(-1)).log()
                eligible=available & ~old.any(-1)
                fields["eligible"]=eligible
            fields[f"{arm}_recovered"]=fields["eligible"] & hit
        stack=torch.stack([v.double().sum(-1) for v in fields.values()],-1).cpu().numpy()
        for group,row in zip(groups[i:i+BATCH],stack,strict=True):
            for metric,v in zip(fields,row,strict=True):
                outcome[str(group)][metric]+=float(v)
    assert sum(x["n"] for x in outcome.values())==ROLES[role][1]
    out=root/"fresh"/"scores"
    out.mkdir(exist_ok=True)
    write(out/f"{role}-{seed}.json",dict(role=role,seed=seed,seal=sha(locked),
          code=sha(Path(__file__)),tape=sha(source),bank=sha(mem),scores=outcome))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--role",choices=tuple(ROLES))
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    if a.role is None:
        seal(a.root)
    else:
        score(a.root,a.role,a.seed)
