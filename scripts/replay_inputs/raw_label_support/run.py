"""Matched fits and causal checks for the record-structured reader."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from larger import panel as nine_panel
from model import ARMS, Reader, parse
from panel import A, FAR, WIDTH, digest, make, verify

SEEDS = (881431, 881449, 881461)
AGES = (0, 16, 64, 256, 1024, 4096)
GROUPS = 32
ARCHIVED_TRAIN = {
    881431: "e67c967422369846dc115af7bb773fd785ed788ee4042d2d79162ecfb394e712",
    881449: "b1ff3c0595d366be049f9ba278c51097a946ccfcd06faba49be49bc224ea45b9",
    881461: "d50aa0d62ff8280acc7622ea38c700a659a066e89dbef8edcdb7dd2df4584285",
}
ARCHIVED_DEV = "f708e336653040915a0b10418eb60023886394919979af3f9d2c787655d37f49"


def write(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, sort_keys=True, allow_nan=False)+"\n")
    pending.replace(path)


def build(seed, arm):
    torch.manual_seed(seed+100982)
    return Reader(arm)


def count(net):
    return sum(p.numel() for p in net.parameters())


def init_digest(net):
    h = sha256()
    for name, value in net.state_dict().items():
        h.update(name.encode()+b"\0")
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def parsed(view, device):
    words, labels, target, sham, positions = view
    records = positions.shape[-1]
    shape = words.shape
    data = torch.from_numpy(words.reshape(-1, words.shape[-1])).long()
    flat_keys, flat_query, flat_value = parse(data, records)
    original_idx = torch.from_numpy((positions == target[..., None]).argmax(-1))
    wrong_idx = torch.from_numpy((positions == sham[..., None]).argmax(-1))
    assert ((positions == target[..., None]).sum(-1) == 1).all()
    assert ((positions == sham[..., None]).sum(-1) == 1).all()
    # Positions are sorted by physical start in the source, as in parser output.
    encoded_positions = torch.nonzero(data[:, :-4] < 24)[:, 1].reshape(-1, records)+2
    expected_positions = torch.from_numpy(positions.reshape(-1, records)).repeat_interleave(2, dim=0)
    assert torch.equal(encoded_positions, expected_positions)
    g = original_idx.reshape(-1).repeat_interleave(2)
    s = wrong_idx.reshape(-1).repeat_interleave(2)
    y = torch.from_numpy(labels.reshape(-1)).long()
    row = torch.arange(len(y))
    assert torch.equal(flat_keys[row,g],flat_query)
    assert torch.equal(flat_value[row,g],y)
    assert (g != s).all()
    assert shape[-2] == 2
    return tuple(z.to(device) for z in (flat_keys, flat_query, flat_value, y, g, s))


@torch.inference_mode()
def metrics(net, data, checkerboard, diagnostics=True):
    net.eval()
    keys, query, val, y, gold, sham = data
    logs = {name: [] for name in ("nll", "answer_accuracy", "both_correct", "address_top1", "gold_mass")}
    if diagnostics:
        logs.update({name: [] for name in ("gold_forced_accuracy", "sham_forced_accuracy",
                    "gold_minus_sham_forced_margin", "value_edit_minus_sham",
                    "only_left_accuracy", "only_right_accuracy")})
    for k,q,v,truth,g,s in zip(*(x.split(2048) for x in data), strict=True):
        prediction, scores = net(k,q,v)
        i=torch.arange(len(truth),device=k.device)
        answers=prediction.argmax(-1)==truth
        logs["nll"].append(F.cross_entropy(prediction,truth,reduction="none"))
        logs["answer_accuracy"].append(answers)
        logs["both_correct"].append(answers.reshape(-1,2).all(-1))
        logs["address_top1"].append(scores.argmax(-1)==g)
        logs["gold_mass"].append(scores.softmax(-1)[i,g])
        native=scores.reshape(-1,2,scores.shape[-1])
        assert torch.equal(native[:,0],native[:,1])
        if not diagnostics:
            continue
        sign=2*truth-1
        def margin(c):
            return (c[:,1]-c[:,0])*sign
        gold_out, sham_out = net.forced(v[i,g]), net.forced(v[i,s])
        logs["gold_forced_accuracy"].append(gold_out.argmax(-1)==truth)
        logs["sham_forced_accuracy"].append(sham_out.argmax(-1)==truth)
        logs["gold_minus_sham_forced_margin"].append(margin(gold_out)-margin(sham_out))
        target_alt, wrong_alt = v.clone(), v.clone()
        target_alt[i,g] = 1-target_alt[i,g]
        wrong_alt[i,s] = 1-wrong_alt[i,s]
        logs["value_edit_minus_sham"].append(margin(net.read(scores,wrong_alt))-margin(net.read(scores,target_alt)))
        for name, mask in (("only_left_accuracy",(True,False)),("only_right_accuracy",(False,True))):
            local, _ = net(k,q,v,mask)
            logs[name].append(local.argmax(-1)==truth)
    out = {k: torch.cat(v).double().mean().item() for k,v in logs.items()}
    if diagnostics and checkerboard:
        assert out["only_left_accuracy"] == out["only_right_accuracy"] == .5
    return out


@torch.inference_mode()
def geometry(net):
    matrices = net.field_affinity().double()
    diagonal = torch.diagonal(matrices,dim1=-2,dim2=-1)
    off = (matrices.sum((-1,-2))-diagonal.sum(-1))/(24*23)
    index = torch.arange(24, device=matrices.device)
    return {"diagonal_gap": (diagonal.mean(-1)-off).tolist(),
            "symbol_top1": (matrices.argmax(-1)==index).double().mean(-1).tolist(),
            "affinities": matrices.tolist()}


@torch.inference_mode()
def symbolic(data):
    keys,q,values,y,g,_=data
    raw=(keys==q[:,None]).float().sum(-1)
    weights=(4*raw).softmax(-1)
    chosen=(weights*values).sum(1)>.5
    assert (raw.argmax(-1)==g).all() and (chosen.long()==y).all()
    return {"address_top1":1.,"answer_accuracy":1.,"both_correct":1.,
            "gold_mass":weights[torch.arange(len(y),device=y.device),g].mean().item()}


def fit(root, seed, device, short=False):
    ages=(0,2,4) if short else AGES
    tape=make(np.random.default_rng(seed+35000),ages[-1]*GROUPS,WIDTH,"train")
    dev=make(np.random.default_rng(182273),16 if short else 256,WIDTH,"dev",True)
    verify(tape,"train")
    verify(dev,"dev")
    seals={"train":digest(tape),"dev":digest(dev)}
    if not short:
        assert seals=={"train":ARCHIVED_TRAIN[seed],"dev":ARCHIVED_DEV}
    dtrain=parsed(tape,device)
    ddev=parsed(dev,device)
    folder=root/str(seed)
    folder.mkdir(exist_ok=False,parents=True)
    weights = {arm: init_digest(build(seed,arm)) for arm in ARMS}
    assert len(set(weights.values())) == 1
    receipt={"seals":seals,"steps":ages[-1],"targets":len(dtrain[3]),"init_sha256":weights,
             "arms":{}}
    for arm in ARMS:
        net=build(seed,arm).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=device.type=="cuda")
        received={}
        elapsed=0.
        prior=perf_counter()
        training_losses=[]
        for step in range(ages[-1]+1):
            if step in ages:
                if device.type=="cuda":
                    torch.cuda.synchronize()
                elapsed+=perf_counter()-prior
                received[step]=metrics(net,ddev,checkerboard=True,diagnostics=False)
                target=folder/f"{arm}-{step}.pt"
                pending=target.with_suffix(".pending")
                torch.save({"weights":net.state_dict(),"seed":seed,"step":step,"arm":arm,
                            "train_sha256":seals["train"]},pending)
                pending.replace(target)
                if device.type=="cuda":
                    torch.cuda.synchronize()
                prior=perf_counter()
            if step==ages[-1]:
                break
            net.train()
            sl=slice(step*GROUPS*2,(step+1)*GROUPS*2)
            k,q,v,y,g,_=(z[sl] for z in dtrain)
            out, scores=net(k,q,v)
            answer_loss=F.cross_entropy(out,y)
            address_loss=F.cross_entropy(scores,g)
            loss=answer_loss + (.5 if net.aux else 0.)*address_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            training_losses.append(loss.detach())
        assert torch.isfinite(torch.stack(training_losses)).all()
        receipt["arms"][arm]={"dev":received,"parameters":count(net),"optimizer_seconds":elapsed}
        print(seed,arm,received[ages[-1]],flush=True)
    write(folder/"fit.safe.json",receipt)


def held(root, seed, device, short=False):
    ages=(0,2,4) if short else AGES
    ready=(seed,) if short else SEEDS
    for s in ready:
        assert (root/str(s)/"fit.safe.json").is_file()
    fresh=13 if short else 512
    cases={str(w):make(np.random.default_rng(812787+i),fresh,w,"test",True)
           for i,w in enumerate((WIDTH,FAR))}
    for panel in cases.values():
        verify(panel,"test")
    cases["9x128"]=nine_panel(fresh)
    data={name:parsed(value,device) for name,value in cases.items()}
    checks={name:digest(p) for name,p in cases.items()}
    counts={name:int(value[0].shape[0]*value[0].shape[1]) for name,value in cases.items()}
    result={"panels":checks,"pairs":counts,"symbolic":{name:symbolic(p) for name,p in data.items()},"arms":{}}
    folder=root/str(seed)
    provenance=json.loads((folder/"fit.safe.json").read_text())
    for arm in ARMS:
        net=build(seed,arm).to(device)
        trajectory={}
        for age in ages:
            checkpoint=torch.load(folder/f"{arm}-{age}.pt",weights_only=True,map_location="cpu")
            assert (checkpoint["seed"],checkpoint["step"],checkpoint["arm"],checkpoint["train_sha256"])==(
                seed,age,arm,provenance["seals"]["train"])
            net.load_state_dict(checkpoint["weights"])
            trajectory[age]={"geometry":geometry(net),
                             "eval":{name:metrics(net,p,checkerboard=name!="9x128")
                                     for name,p in data.items()}}
        result["arms"][arm]=trajectory
    write(folder/"held.safe.json",result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("fixture","fixture_cuda","fit","held"))
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",choices=SEEDS,type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.role.startswith("fixture"):
        device=torch.device("cuda" if args.role.endswith("cuda") else "cpu")
        fit(args.root,args.seed,device,short=True)
        held(args.root,args.seed,device,short=True)
    elif args.role=="fit":
        fit(args.root,args.seed,torch.device("cuda"))
    else:
        held(args.root,args.seed,torch.device("cuda"))
