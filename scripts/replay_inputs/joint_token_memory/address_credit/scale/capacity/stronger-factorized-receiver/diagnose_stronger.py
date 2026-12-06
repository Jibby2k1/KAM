"""Decompose the fixed 1.7B receiver comparison and bound selective-use headroom."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fit_stronger import ARMS, BATCH, PASSES, SEEDS, components, neutral, read, role, seed_data, sha, subset, write
from joint_factor_receiver import CAP, JointFactorReceiver


def decomposition(net, rows, dose, arm):
    lp = rows["lp"]
    cache = {k:v for k,v in rows.items() if k!="lp"}
    cache["old_alpha"] = dose["lexical"]*cache["valid"].any(-1)
    cache["gate"] = lp.new_full(lp.shape[:-1],dose["global_dose"])
    truth = torch.zeros_like(cache["new"][...,0],dtype=torch.long)
    captured = {}
    def capture(_, args, output):
        captured["cues"], captured["delta"] = args[0],output
    hook = net.set_correction.register_forward_hook(capture)
    try:
        prob, neutral_p = net(lp,cache,truth)
    finally:
        hook.remove()

    ids = cache["new"]
    pos = torch.arange(ids.shape[-1],device=ids.device)
    first = ~((ids[..., :, None]==ids[..., None, :]) & (pos[:,None]>pos[None,:])).any(-1)
    body_on = lp.gather(-1,ids).double().exp()
    body_mass = (first*body_on).sum(-1)
    old = (ids[..., :,None]==cache["old"][...,None,:])
    old_vote = cache["old_w"].double()*cache["valid"]
    lexical_vote_mass = (old*first[..., :,None]*old_vote[...,None,:]).sum((-1,-2))
    alpha = cache["old_alpha"].double()
    lexical_mass = (1-alpha)*body_mass+alpha*lexical_vote_mass
    odds = (2*torch.tanh(captured["delta"].squeeze(-1).double()/2)).exp()
    g = cache["gate"].double()
    if arm=="factorized":
        m = captured["cues"][...,1].double()
        mass = m*odds/(1+m*(odds-1))
    else:
        gate = g*odds/(1+g*(odds-1))
        mass = (1-gate)*lexical_mass+gate*((1-CAP)*body_mass+CAP)
    hit = (ids==0).any(-1)
    event = torch.where(hit,mass,1-mass)
    assert bool(((event>0)&(prob>0)&(prob<=event+2e-6)).all())
    nll = -prob.double().log()
    membership = -event.log()
    return prob.double(), neutral_p.double(), hit, nll, membership, nll-membership


@torch.inference_mode()
def run(root):
    device = torch.device("cuda")
    data, receipt = role(root,"validation")
    dose_path = root/"CALIBRATED_DOSES.json"
    dose = read(dose_path)
    prefix = root/"calibration"/"fit"
    keys = ("nll","membership","conditional","hit_n","hit_nll","miss_nll")
    all_seeds = []
    for seed in SEEDS:
        case = read(prefix/f"{seed}.json")
        assert case["calibration"]==sha(dose_path) and case["validation"]==receipt
        heads = {}
        for arm in ARMS:
            file = prefix/f"{seed}-{arm}-{PASSES}.pt"
            assert sha(file)==case["histories"][arm][-1]["sha256"]
            model = JointFactorReceiver(arm).to(device).eval()
            model.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
            heads[arm] = model
        rows = seed_data(data,seed,device)
        all_losses = {a:[] for a in (*ARMS,"references")}
        for i in range(0,len(rows["lp"]),BATCH):
            b = subset(rows,slice(i,i+BATCH))
            results = {a:decomposition(head,b,dose["matched"],a) for a,head in heads.items()}
            f,m = (results[a] for a in ARMS)
            torch.testing.assert_close(f[1],m[1],rtol=0,atol=0)
            assert torch.equal(f[2],m[2])
            membership = f[2]
            for arm,(p,p0,hit,nll,member,cond) in results.items():
                all_losses[arm].append(torch.stack((nll,member,cond,hit,
                                                    nll*hit,nll*(~hit)),-1).cpu().numpy())
            parts = components(b)
            lexical = neutral(parts,dose["lexical"]["lexical"],0).double()
            native = parts[0].double()
            # This oracle chooses the assigned target probability after observing the label.
            oracle = torch.maximum(lexical,torch.maximum(f[0],m[0]))
            all_losses["references"].append(-torch.stack((lexical,native,oracle,f[1]),-1).log().cpu().numpy())
        case_arrays = {a:np.concatenate(v) for a,v in all_losses.items()}
        a = {arm:dict(zip(keys,case_arrays[arm].mean(0).tolist(),strict=True)) for arm in ARMS}
        for arm in ARMS:
            np.testing.assert_allclose(a[arm]["nll"],case["histories"][arm][-1]["validation"],
                                       rtol=0,atol=1e-8)
        reference = dict(zip(("lexical","native","label_oracle","neutral"),
                             case_arrays["references"].mean(0).tolist(),strict=True))
        a["references"] = reference
        all_seeds.append(dict(seed=seed,fit_receipt=sha(prefix/f"{seed}.json"),results=a))
    write(root/"STRONGER_ARCHIVAL_DIAGNOSTIC.json",dict(
        validation=receipt,dose=sha(dose_path),source="archival-validation",targets=49152,
        code=sha(Path(__file__)),seeds=all_seeds))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root)
