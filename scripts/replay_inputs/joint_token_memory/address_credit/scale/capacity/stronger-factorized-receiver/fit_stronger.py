"""Select shared lexical/global doses and fit paired frozen receivers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from joint_factor_receiver import CAP, JointFactorReceiver

SEEDS = (220517, 220531, 220549)
ARMS = ("factorized","mixture")
LEXICAL = (0.,.025,.050,.080,.120)
GLOBAL = (.010,.025,.050,.100,.150)
BATCH = 512
PASSES = 4


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    assert not path.exists()
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(path)


def role(root, name):
    z = root/"calibration"/f"{name}.npz"
    receipt = z.with_suffix(".json")
    r = read(receipt)
    assert r["role"] == name and r["data"] == sha(z)
    assert r["code"] == sha(root/"capture_stronger.py")
    assert r["qualified"] == sha(root/"STRONGER_QUALIFIED.json")
    assert (tuple(r["shape"]),r["groups"])==(
        ((1024,128),946) if name=="train" else ((384,128),324))
    assert tuple(r["seeds"]) == SEEDS
    return np.load(z,allow_pickle=False), sha(receipt)


def seed_data(data, seed, device):
    arrays = {k: data[f"{seed}_{k}"] for k in ("lp","new","old","new_w","old_w","valid")}
    rows = {k:torch.from_numpy(v.reshape(-1,v.shape[-1])).to(device) for k,v in arrays.items()}
    rows["old"] = rows["old"].long()
    rows["new"] = rows["new"].long()
    return rows


def components(rows):
    p = rows["lp"][...,0].float().exp()
    old_vote = ((rows["old"]==0)*rows["old_w"]*rows["valid"]).sum(-1)
    new_vote = ((rows["new"]==0)*rows["new_w"]).sum(-1)
    active = rows["valid"].any(-1)
    return p, old_vote, new_vote, active


def neutral(parts, lexical, gate):
    p, old, new, active = parts
    l = lexical*active
    return (1-gate)*((1-l)*p+l*old)+gate*((1-CAP)*p+CAP*new)


def nll(p):
    assert bool((torch.isfinite(p) & (p>0)).all())
    return -p.double().log().mean()


def calibrate(root):
    train, source = role(root,"train")
    pairs = [(l,g) for l in LEXICAL for g in (0.,*GLOBAL)]
    by_seed = {}
    for seed in SEEDS:
        parts = components(seed_data(train,seed,"cpu"))
        by_seed[seed] = [float(nll(neutral(parts,l,g))) for l,g in pairs]
    pooled = np.array(list(by_seed.values())).mean(0)
    results = {pair:float(v) for pair,v in zip(pairs,pooled,strict=True)}
    def choose(candidates):
        l,g = min(candidates,key=lambda pair:(results[pair],sum(pair),pair[1]))
        return dict(lexical=l,global_dose=g,nll=results[l,g])
    out = root/"CALIBRATED_DOSES.json"
    write(out,dict(train_capture=source,protocol=sha(root/"STRONGER_CALIBRATION.md"),code=sha(Path(__file__)),
                   matched=choose([p for p in pairs if p[1]>0]),
                   lexical=choose([p for p in pairs if p[1]==0]),
                   native=results[0.,0.],
                   grid=[dict(lexical=l,global_dose=g,nll=results[l,g],
                              seed_nll=[v[i] for v in by_seed.values()]) for i,(l,g) in enumerate(pairs)]))


def subset(rows, idx):
    return {k:v[idx] for k,v in rows.items()}


def predict(net, rows, dose):
    cache = {k:v for k,v in rows.items() if k!="lp"}
    cache["old_alpha"] = dose["lexical"]*cache["valid"].any(-1)
    cache["gate"] = rows["lp"].new_full(rows["lp"].shape[:-1],dose["global_dose"])
    truth = torch.zeros_like(cache["new"][...,0],dtype=torch.long)
    p, _ = net(rows["lp"],cache,truth)
    return p


@torch.inference_mode()
def measure(net, rows, dose):
    outputs = []
    for idx in range(0,len(rows["lp"]),BATCH):
        outputs.append(predict(net,subset(rows,slice(idx,idx+BATCH)),dose))
    return float(nll(torch.cat(outputs)))


def fit(root, seed):
    device = torch.device("cuda")
    train, train_receipt = role(root,"train")
    dev, dev_receipt = role(root,"validation")
    calibr = root/"CALIBRATED_DOSES.json"
    dose = read(calibr)
    assert dose["train_capture"] == train_receipt
    assert dose["code"] == sha(Path(__file__))
    assert dose["protocol"] == sha(root/"STRONGER_CALIBRATION.md")
    train = seed_data(train,seed,device)
    held = seed_data(dev,seed,device)
    parts = components(held)
    controls = dict(native=float(nll(parts[0])),
                    full=float(-np.asarray(dev["full"],dtype=np.float64).mean()),
                    lexical=float(nll(neutral(parts,dose["lexical"]["lexical"],0))),
                    neutral=float(nll(neutral(parts,dose["matched"]["lexical"],dose["matched"]["global_dose"]))))
    n = len(train["lp"])
    assert n%BATCH==0
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(n) for _ in range(PASSES)]).astype("<i8")
    order_id = hashlib.sha256(order.tobytes()).hexdigest()
    permutations = torch.as_tensor(order,device=device)
    out = root/"calibration"/"fit"
    out.mkdir(exist_ok=True)
    receipt = out/f"{seed}.json"
    assert not receipt.exists()
    histories = {}
    assert PASSES == len(permutations)
    for arm in ARMS:
        opt_model = JointFactorReceiver(arm).to(device)
        assert sum(p.numel() for p in opt_model.parameters()) == 16
        with torch.no_grad():
            sample = subset(train,slice(0,BATCH))
            z = neutral(components(sample),dose["matched"]["lexical"],dose["matched"]["global_dose"])
            torch.testing.assert_close(predict(opt_model,sample,dose["matched"]),z,atol=3e-7,rtol=0)
        opt = torch.optim.AdamW(opt_model.parameters(),lr=.01,weight_decay=0.)
        history = []
        for epoch,epoch_order in enumerate(permutations,1):
            for idx in epoch_order.split(BATCH):
                opt.zero_grad(set_to_none=True)
                p = predict(opt_model,subset(train,idx),dose["matched"])
                loss = -p.log().mean()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(opt_model.parameters(),1.)
                assert bool(torch.isfinite(norm))
                opt.step()
            state = out/f"{seed}-{arm}-{epoch}.pt"
            assert not state.exists()
            temp = state.with_suffix(".partial")
            torch.save(opt_model.state_dict(),temp)
            temp.replace(state)
            history.append(dict(epoch=epoch,targets=epoch*n,validation=measure(opt_model,held,dose["matched"]),
                                sha256=sha(state)))
        histories[arm] = history
    write(receipt,dict(seed=seed,order=order_id,controls=controls,histories=histories,
                       calibration=sha(calibr),train=train_receipt,validation=dev_receipt,gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    if a.seed is None:
        calibrate(a.root)
    else:
        fit(a.root,a.seed)
