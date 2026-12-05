"""Learn factual revision and auditor quality from the same visible tapes."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from auditor import ERROR, draw_pair, fixture, forecast
from model import revise
from run import digest, expected, model_digest, serial
from source import FIT, SEEDS

ARMS = ("direct", "signed", "explicit")
AGES = (0, 16, 64, 192, 384, 640)
AGREE = tuple((1 - k)**2 + k**2 for k in ERROR)
BATCH = 80
WIDTH = 8
INPUTS = 13


def pack(p, paired, device):
    def as_tensor(v, dtype=torch.float32):
        return torch.as_tensor(v, dtype=dtype, device=device)
    seen_bool = p["audit_seen"]
    seen = as_tensor(seen_bool)
    audit_id = as_tensor(p["audit"], torch.long)
    onehot = F.one_hot(audit_id, 2) * seen[..., None]
    raw = [as_tensor(2 * p[x].astype(np.int8) - 1) * seen for x in ("first", "second")]
    tail = seen.shape[1]
    lane = as_tensor(paired)[:, None].expand(-1, tail)
    history = (onehot*(raw[0] + raw[1])[...,None]).cumsum(1)
    counts = onehot.cumsum(1)
    tally = history / (2 * (1 + counts))
    src = as_tensor(p["source"], torch.long)
    report = 2 * as_tensor(p["report"]) - 1
    hazard = as_tensor(p["hazard"])
    h = hazard[:, None].expand(-1, tail)
    badge = as_tensor(p["badges"])[:, None].expand(-1, tail, -1)
    reports = torch.cat((F.one_hot(src, 2), report[...,None]), 2)
    context = torch.cat((onehot, torch.stack((*raw, lane, h * 4), dim=2), badge, tally), dim=2)
    return context, reports, src, report, hazard, tally.gather(2, src[...,None])[...,0]


class Learner(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.encoder = nn.GRU(INPUTS, WIDTH, batch_first=True)
        self.agreement = nn.Linear(WIDTH, 1)
        self.fact = nn.Linear(WIDTH + 1, 2)
        nn.init.zeros_(self.fact.weight)
        nn.init.zeros_(self.fact.bias)
        nn.init.zeros_(self.agreement.weight)
        nn.init.constant_(self.agreement.bias, float(np.log(np.mean(AGREE) / (1 - np.mean(AGREE)))))

    def forward(self, x, trace=False):
        context, reports, src, sign, h, tally = x
        entered = reports if self.arm == "direct" else F.pad(reports[:, :-1], (0, 0, 1, 0))
        v, _ = self.encoder(torch.cat((context, entered), 2))
        q = self.agreement(v)[..., 0].sigmoid()
        scalar = (q.detach() - .72) * 4 if self.arm == "explicit" else tally
        raw = self.fact(torch.cat((v, scalar[..., None]), 2))
        if self.arm == "direct":
            return torch.sigmoid(raw[...,1] - raw[...,0]), q
        evidence = 6 * torch.tanh(raw / 6)
        impulse = evidence.gather(2, src[...,None])[...,0] * sign
        f = torch.full_like(h,.5)
        history, prior = [], []
        for d in impulse.unbind(1):
            prior.append(f)
            f = revise(f,d,h)
            history.append(f)
        result = torch.stack(history,1)
        if trace:
            return result, q, torch.stack(prior,1), raw, scalar
        return result, q


def make(arm, seed, device):
    torch.manual_seed(seed)
    return Learner(arm).to(device)


def fit(seed, root, device):
    home = root / str(seed)
    home.mkdir(exist_ok=False)
    size = BATCH * AGES[-1]
    lanes = draw_pair(seed, size, 24, FIT)
    rng = np.random.default_rng(np.random.SeedSequence((709671,seed)))
    paired = rng.permutation(size) < size // 2
    data = dict(lanes["paired"], second=np.where(paired[:,None], lanes["paired"]["second"],
                                               lanes["separate"]["second"]))
    auxiliary = rng.random((size,24)) < np.asarray(AGREE)[data["audit_type"],None]
    x = pack(data,paired,device)
    y = torch.as_tensor(data["target"],dtype=torch.float32,device=device)
    a = torch.as_tensor(auxiliary,dtype=torch.float32,device=device)
    outputs = {}
    for arm in ARMS:
        model = make(arm,seed,device)
        ini = model_digest(model)
        optim = torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.003)
        files = {}
        for step in range(AGES[-1]+1):
            if step in AGES:
                cp = home / f"{arm}-{step}.pt"
                torch.save({"age":step,"weights":model.state_dict()},cp)
                files[step] = sha256(cp.read_bytes()).hexdigest()
            if step == AGES[-1]:
                break
            sl = slice(step*BATCH,(step+1)*BATCH)
            fact, audit = model(tuple(v[sl] for v in x))
            risk = F.binary_cross_entropy(fact,y[sl]) + .4*F.binary_cross_entropy(audit,a[sl])
            optim.zero_grad(set_to_none=True)
            risk.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
        outputs[arm] = {"params":sum(v.numel() for v in model.parameters()),"initial":ini,"ages":files}
    assert len({o["params"] for o in outputs.values()})==1 and len({o["initial"] for o in outputs.values()})==1
    serial(home/"fit.safe.json",{"seed":seed,"targets":y.numel(),"auxiliary":a.numel(),
                                "fit_sha256":digest([*data.values(),paired,auxiliary]),"arms":outputs})


def panel_set():
    result = {**draw_pair(519032,2592,32)}
    result["correlated"] = draw_pair(519071,2592,32,copy_error=.52)["paired"]
    return result


def edit_set():
    p = draw_pair(519105,8192,26)["paired"]
    q,_ = forecast(p, True)
    t = 14
    ix = np.flatnonzero(abs(q[:,t-1]-.5)>=.16)[:1024]
    assert len(ix)==1024
    old = {k:v[ix].copy() for k,v in p.items()}
    sign = np.where(q[ix,t-1]<.5, 1., -1.)
    old["report"][:,t] = sign>0
    old["audit"][:,t] = old["source"][:,t]
    old["audit_seen"][:,t] = True
    versions = []
    for a,b in ((1,1),(0,0),(1,0),(0,1)):
        new = {k:v.copy() for k,v in old.items()}
        new["first"][:,t] = a
        new["second"][:,t] = b
        versions.append(new)
    return versions,t,sign


def combine(x):
    p = np.asarray(x)
    return .5*((p[0]+p[1])-(p[2]+p[3]))


def infer_q(agreement):
    return np.clip((AGREE[0] - agreement) / (AGREE[0] - AGREE[1]),0.,1.)


def metrics(pred, a_prob, q, a_q, d):
    regret = (expected(q,pred)-expected(q,q)).mean(1)
    aq = infer_q(a_prob[:,-1])
    at = d["audit_type"].astype(float)
    return {"per_history_regret":regret.tolist(),"fact_regret":float(regret.mean()),
            "fact_sampled_nll":float(expected(d["target"],pred).mean()),
            "audit_brier":float(np.square(aq-at).mean()),"audit_accuracy":float(((aq>=.5)==at).mean()),
            "audit_mae_oracle":float(abs(aq-a_q[:,-1]).mean())}


def causal(model, xs, t, sign, arm):
    fact, score, routes = [], [], []
    for x in xs:
        result = model(x,trace=arm!="direct")
        f, a = result[:2]
        fact.append(f.cpu().numpy()[:,t:t+5])
        score.append(a.cpu().numpy()[:,t])
        if arm!="direct":
            routes.append(result[2:])
    out = {"fact_edit":(combine(fact)*sign[:,None]).mean(0).tolist(),
           "quality_edit":float(combine(score).mean())}
    if arm=="explicit":
        src = xs[0][2][:,t]
        y = xs[0][3][:,t]
        h = xs[0][4]
        i = torch.arange(len(y),device=y.device)
        sensitivity = model.fact.weight[:,-1]
        effects, undo = [], []
        for left,right in ((0,2),(1,3)):
            prior_l, raw_l, x_l = routes[left]
            prior_r, raw_r, x_r = routes[right]
            torch.testing.assert_close(prior_l[:,t],prior_r[:,t],rtol=0,atol=3e-7)
            new_source = raw_r[i,t,src]+sensitivity[src]*(x_l[:,t]-x_r[:,t])
            reverted = raw_l[i,t,src]+sensitivity[src]*(x_r[:,t]-x_l[:,t])
            sham = raw_r[:,t].clone()
            sham[i,1-src] += sensitivity[src]*(x_l[:,t]-x_r[:,t])
            unmodified = revise(prior_r[:,t],6*torch.tanh(sham[i,src]/6)*y,h)
            torch.testing.assert_close(unmodified.cpu(), torch.from_numpy(fact[right][:,0]), rtol=0, atol=3e-7)
            d = revise(prior_r[:,t],6*torch.tanh(new_source/6)*y,h)
            e = revise(prior_l[:,t],6*torch.tanh(reverted/6)*y,h)
            effects.append((d.cpu().numpy()-fact[right][:,0])*sign)
            undo.append((fact[left][:,0]-e.cpu().numpy())*sign)
        out["only_quality_add"] = float(np.asarray(effects).mean())
        out["only_quality_remove"] = float(np.asarray(undo).mean())
        out["wrong_source"] = 0.
    return out


@torch.inference_mode()
def held(seed,root,device):
    home = root / str(seed)
    raw = (home/"fit.safe.json").read_bytes()
    ledger = json.loads(raw)
    panels = panel_set()
    info = {}
    refs = {}
    for k,d in panels.items():
        paired = k!="separate"
        q,a = forecast(d,paired,.52 if k=="correlated" else 0.)
        info[k] = (d,pack(d,np.full(len(q),paired),device),q,a)
        refs[k]={"fact_sampled_nll":float(expected(d["target"],q).mean()),
                 "audit_brier":float(np.square(a[:,-1]-d["audit_type"]).mean()),
                 "audit_accuracy":float(((a[:,-1]>=.5)==d["audit_type"]).mean())}
    ed,t,sign = edit_set()
    xs = [pack(v,np.ones(len(sign),bool),device) for v in ed]
    result = {}
    for arm in ARMS:
        model = make(arm,seed,device).eval()
        track = {}
        for age in AGES:
            p = home / f"{arm}-{age}.pt"
            assert sha256(p.read_bytes()).hexdigest()==ledger["arms"][arm]["ages"][str(age)]
            saved = torch.load(p,weights_only=True,map_location=device)
            assert saved["age"]==age
            model.load_state_dict(saved["weights"])
            points = {}
            for k,(d,x,q,a) in info.items():
                y, aq = [v.cpu().numpy() for v in model(x)]
                points[k]=metrics(y,aq,q,a,d)
            track[age]={"panels":points,"edit":causal(model,xs,t,sign,arm)}
        result[arm]=track
    exact_edits=[forecast(v,True) for v in ed]
    oracle_edit = {"fact_edit": (combine([d[0][:,t:t+5] for d in exact_edits])*sign[:,None]).mean(0).tolist(),
                   "quality_edit": float(combine([AGREE[0]+(AGREE[1]-AGREE[0])*d[1][:,t] for d in exact_edits]).mean())}
    serial(home/"held.safe.json",{"seed":seed,"receipt_sha256":sha256(raw).hexdigest(),
                                  "panel_hashes":{k:digest(v.values()) for k,v in panels.items()},
                                  "exact":refs,"exact_edit":oracle_edit,"tracks":result})


def check(device):
    fixture()
    p = draw_pair(15321,32,16)["paired"]
    x = pack(p,np.ones(32,bool),device)
    models = [make(a,SEEDS[0],device) for a in ARMS]
    assert len(set(map(model_digest,models)))==1
    with torch.inference_mode():
        y = [m(x) for m in models]
        assert all(torch.equal(a[0],y[0][0]) and torch.equal(a[1],y[0][1]) for a in y)


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("fixture","fit","held"))
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",choices=SEEDS,type=int)
    cli.add_argument("--cpu",action="store_true")
    args=cli.parse_args()
    d=torch.device("cpu" if args.cpu else "cuda")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if args.role=="fixture":
        check(d)
    else:
        (fit if args.role=="fit" else held)(args.seed,args.root,d)
