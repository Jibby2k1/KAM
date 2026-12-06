"""Jointly train and score paired subword decoders with or without record identity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VOCAB = 50257
BATCH = 16
AGES = (0, 128, 256, 512, 768, 1024)
SEEDS = (881431, 881449, 881461)
ARMS = ("retained", "independent", "fresh", "plain")
HELD = ("2022", "2023", "jerome", "collins", "gaskell")
NAMES = ("windows", "value", "second", "age", "depth")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


class Block(nn.Module):
    def __init__(self, width=128, heads=4):
        super().__init__()
        self.heads = heads
        self.input_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width*3)
        self.output = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width*4), nn.GELU(), nn.Linear(width*4, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.input_norm(x)).reshape(batch, length, 3, self.heads, width//self.heads).permute(2,0,3,1,4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.output(attended.transpose(1,2).reshape(batch,length,width))
        return x + self.mlp(self.mlp_norm(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB,128)
        self.positions = nn.Embedding(128,128)
        self.blocks = nn.Sequential(Block(),Block())
        self.norm = nn.LayerNorm(128)
        self.cache = nn.Parameter(torch.tensor([0.75, -0.40, -2.0, -1.0]))
        nn.init.normal_(self.tokens.weight, std=.02)
        nn.init.normal_(self.positions.weight, std=.02)

    def forward(self, tokens):
        h = self.tokens(tokens) + self.positions(torch.arange(tokens.shape[1],device=tokens.device))
        h = self.blocks(h)
        return F.linear(self.norm(h[:,64:]), self.tokens.weight)


def cache_components(local, targets, first, second, age, depth, coefficients):
    """Return each arm's correct-token probability using only prefix-derived components."""
    depth_scale, age_scale, fresh_logit, retain_logit = coefficients.unbind()
    valid = depth > 0
    score = depth_scale * depth + age_scale * torch.log1p(age / 8.0)
    weights = torch.softmax(score.masked_fill(~valid,-10000.), dim=-1) * valid
    first_match = first == targets[..., None]
    first_mass = (weights * first_match).sum(-1)
    fresh_gate = .5 * torch.sigmoid(fresh_logit) * valid.any(dim=-1)
    fresh = (1-fresh_gate)*local + fresh_gate*first_mass
    match = first_match[:, :-1]
    old_weights = weights[:, :-1]
    second_match = second[:, :-1] == targets[:,1:,None]
    first_prior = first_mass[:, :-1]
    joint = (old_weights * match * second_match).sum(-1)
    independent = (old_weights * second_match).sum(-1)
    retained = joint / torch.where(first_prior>0, first_prior, 1.)
    posterior = fresh_gate[:, :-1] * first_prior / fresh[:, :-1]
    gate = .8 * torch.sigmoid(retain_logit) * posterior
    pad = lambda x:F.pad(x,(1,0))
    extended = {"retained": (1-pad(gate))*fresh + pad(gate*retained),
                "independent": (1-pad(gate))*fresh + pad(gate*independent),
                "fresh": fresh, "plain":local}
    traces = {"posterior":pad(posterior), "branch_gate":pad(gate),
              "support":pad(first_prior)>0, "joint_correct":pad(joint)>0,
              "different_record_only":(pad(first_prior)>0)&(pad(joint)==0)&(pad(independent)>0),
              "record_kl":pad(-torch.log(torch.where(first_prior>0,first_prior,1.)))}
    return extended, traces


def read(root, receipt, name):
    path = root / f"{name}.npz"
    if sha(path) != receipt["domains"][name]["sha256"]:
        raise ValueError(f"changed tape: {name}")
    with np.load(path) as f:
        arrays={k: np.ascontiguousarray(f[k].astype(np.int32)) for k in NAMES}
        groups=f["groups"]
    return arrays, groups


def batch(model, tape, ids, device):
    inputs = tuple(torch.from_numpy(tape[k][ids]).to(device) for k in NAMES)
    window, first, second, age, depth = inputs
    x = window[:,:128].long()
    y = window[:,65:].long()
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        logits = model(x)
    correct_nll = F.cross_entropy(logits.float().flatten(0,1), y.flatten(),reduction="none").reshape(y.shape)
    components,traces = cache_components((-correct_nll).exp(), y, first, second, age, depth, model.cache)
    losses = {k:-v.log() for k,v in components.items()}
    losses["plain"] = correct_nll
    return losses,traces


@torch.inference_mode()
def evaluate(model, tape, device):
    model.eval()
    length=len(tape["windows"])
    out={}
    for begin in range(0,length,BATCH):
        block = slice(begin,begin+BATCH)
        losses,traces = batch(model,tape,block,device)
        for key,v in {**losses,**traces}.items():
            out.setdefault(key,[]).append(v.cpu().numpy().ravel())
    result={k: np.concatenate(v) for k,v in out.items()}
    no_support=~result["support"]
    np.testing.assert_array_equal(result["retained"][no_support],result["fresh"][no_support])
    np.testing.assert_array_equal(result["independent"][no_support],result["fresh"][no_support])
    return result


def summarize(data, arm):
    supported=data["support"]
    return {"nll":float(data[arm].astype(np.float64).mean()),
            "fresh_nll":float(data["fresh"].astype(np.float64).mean()),
            "conditional_on_minus_off":float((data["independent"]-data["retained"]).astype(np.float64).mean()),
            "supported_fraction":float(supported.mean()),
            "mean_gate":float(data["branch_gate"].mean()),
            "record_kl_when_supported":float(data["record_kl"][supported].mean()) if np.any(supported) else 0.}


def fit(root, seed, device, smoke=False):
    opened = json.loads((root/"fit-source.json").read_text())
    train,_ = read(root,opened,"train")
    dev,_ = read(root,opened,"dev")
    base= root/f"seed-{seed}"
    base.mkdir(exist_ok=True)
    if (base/"seal.json").exists():
        raise FileExistsError(base/"seal.json")
    nsteps=2 if smoke else AGES[-1]
    ages=(0,1,2) if smoke else AGES
    if smoke:
        dev={k:v[:BATCH] for k,v in dev.items()}
    rng=np.random.default_rng(seed+733)
    n=len(train["windows"])
    needed=nsteps*BATCH
    order=np.concatenate([rng.permutation(n) for _ in range(math.ceil(needed/n))])[:needed].reshape(nsteps,BATCH)
    run = {"seed":seed,"fit_tape":sha(root/"fit-source.json"),"code":sha(Path(__file__)),
           "order":hashlib.sha256(order.tobytes()).hexdigest(),"exposures": int(order.size*64),
           "smoke":smoke,"arms":{},"device":str(device),"torch":str(torch.__version__)}
    initial=None
    for arm in ARMS:
        torch.manual_seed(seed)
        model=Decoder().to(device)
        weights = [v.detach().cpu().numpy().tobytes() for v in model.state_dict().values()]
        check=hashlib.sha256(b"".join(weights)).hexdigest()
        if initial is None:
            initial=check
        if initial!=check:
            raise ValueError("unpaired initialization")
        run["initial"]=initial
        run["parameters"]=sum(p.numel() for p in model.parameters())
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01, fused=device.type=="cuda")
        best=float("inf")
        selected=None
        found=[]
        losses_pending=[]
        start=time.monotonic()
        for step in range(nsteps+1):
            if step in ages:
                state=summarize(evaluate(model, dev, device),arm)
                state.update(step=step,scalars=model.cache.detach().cpu().tolist(),
                             train_nll_since_previous=(float(torch.stack(losses_pending).mean().item())
                                                       if losses_pending else None))
                found.append(state)
                losses_pending.clear()
                if state["nll"] < best:
                    best,selected=state["nll"],step
                    torch.save(model.state_dict(),base/f"{arm}.pt")
                print(seed,arm,step,round(state["nll"],6),flush=True)
                model.train()
            if step==nsteps:
                break
            opt.param_groups[0]["lr"] = .001*min(1.,(step+1)/32)*(.2+.8*(1+math.cos(math.pi*step/nsteps))/2)
            opt.zero_grad(set_to_none=True)
            losses,_=batch(model,train,order[step],device)
            loss=losses[arm].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses_pending.append(loss.detach())
        run["arms"][arm]={"selected":selected,"trace":found,
                         "sha256":sha(base/f"{arm}.pt"),"seconds":time.monotonic()-start}
    write(base/"seal.json",run)


def score(root, seed, device):
    held=json.loads((root/"held-source.json").read_text())
    base=root/f"seed-{seed}"
    seals={s:json.loads((root/f"seed-{s}/seal.json").read_text()) for s in SEEDS}
    if any(receipt["fit_tape"]!=sha(root/"fit-source.json") or
           receipt["exposures"]!=1_048_576 or receipt["smoke"] or
           receipt["code"] != sha(Path(__file__)) for receipt in seals.values()):
        raise ValueError("invalid or incomplete paired seal")
    receipt={"seals":{s:sha(root/f"seed-{s}/seal.json") for s in SEEDS},
             "held_source":sha(root/"held-source.json"),"domains":{}}
    for name in HELD:
        tape,groups=read(root,held,name)
        outputs={"groups":np.repeat(groups,64)}
        for arm in ARMS:
            checkpoint=base/f"{arm}.pt"
            if sha(checkpoint)!=seals[seed]["arms"][arm]["sha256"]:
                raise ValueError(f"{arm} checkpoint changed")
            model=Decoder().to(device)
            model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
            data=evaluate(model,tape,device)
            outputs[arm]=data[arm]
            if arm=="retained":
                for field in ("independent","fresh","plain","support","posterior","record_kl",
                              "branch_gate","joint_correct","different_record_only"):
                    outputs[f"frozen_{field}"]=data[field]
        target=base/f"held-{name}.npz"
        if target.exists():
            raise FileExistsError(target)
        np.savez_compressed(target,**outputs)
        receipt["domains"][name]={"sha256":sha(target),"targets":len(outputs["groups"])}
    write(base/"held.json",receipt)


def fixture():
    torch.manual_seed(1234)
    model=Decoder().eval()
    x=torch.randint(0,VOCAB,(1,128))
    change=x.clone()
    change[:,93:]=torch.randint(0,VOCAB,(1,35))
    with torch.no_grad():
        torch.testing.assert_close(model(x)[:,:29], model(change)[:,:29], atol=0,rtol=0)
    dtype=torch.float64
    local=torch.full((1,3),.05,dtype=dtype)
    targets=torch.tensor([[7,5,9]])
    first=torch.tensor([[[7,8],[4,3],[9,9]]])
    second=torch.tensor([[[5,9],[9,3],[1,9]]])
    age=torch.tensor([[[12,24],[8,16],[12,16]]])
    depth=torch.tensor([[[4,3],[2,3],[4,3]]])
    p, traces=cache_components(local,targets,first,second,age,depth,model.cache.double())
    assert p["retained"][0,1]>p["independent"][0,1]>p["fresh"][0,1]
    assert traces["support"].tolist()==[[False,True,False]]
    for name in ("retained","independent"):
        torch.testing.assert_close(p[name][~traces["support"]],p["fresh"][~traces["support"]],rtol=0,atol=0)
    grad=torch.autograd.grad(-p["retained"].log().sum(),model.cache)[0]
    assert torch.isfinite(grad).all() and grad.abs().min()>0
    print("Causal transformer, record identity, unsupported equality and all four gradients verified.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","fit","held"))
    parser.add_argument("root",nargs="?",type=Path)
    parser.add_argument("--seed",default=SEEDS[0],type=int,choices=SEEDS)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.stage=="fixture":
        fixture()
    elif args.stage=="fit":
        fit(args.root,args.seed,torch.device(args.device),args.smoke)
    else:
        score(args.root,args.seed,torch.device(args.device))
