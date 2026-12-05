"""Fit and evaluate explicit token correspondence on archived English panels."""

from argparse import ArgumentParser
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from features import FEATURE_NAMES, hypotheses, name_spans, rule_sign, rules, tokens
from prepare import CHOICE, MANIFEST, packed, sha, signed, source
from prepare_kam_evidence_binding import templates

STUDY = "kam-factored-english-binding-v1"
SEEDS = (733301,733303,733307,733309,733313,733321,733327,733331)
AGES = (0,1,4,16,32,64,128)
ARMS = ("endpoint","span")
FALLBACK = math.log(.25)
EPS = 1e-9


def genotype(bank, name, control=None):
    raw = []
    observed = 0
    for case in bank:
        names = [item["name"] for item in case["keys"]]
        for item, visible in zip(case["keys"],names,strict=True):
            if not item["passage"].startswith(visible+". "):
                raise ValueError("An article's visible title does not match its passage header")
        views = sorted(case["views"],key=lambda view:(view["role"],view["assignment"]))
        if [(x["role"],x["assignment"]) for x in views] != [(0,0),(0,1),(1,0),(1,1)]:
            raise ValueError("A source quartet changed its wording cells")
        expected = next((frame.roles for layout in templates().values() for frame in layout if frame.key == case["family"]),None)
        if expected is None or any(len(tokens(term))!=1 for term in expected):
            raise ValueError("Registered source role label did not reproduce")
        example = []
        for view in views:
            cue = expected[view["role"]]
            other = expected[1-view["role"]]
            lower = tokens(view["note"])
            if lower.count(cue)!=1 or lower.count(other)!=1 or cue not in tokens(view["request"]):
                raise ValueError("Source-owned role words do not reproduce visible input")
            typed = tuple(sorted((cue,other), key=lower.index))
            note = view["note"]
            if control is not None:
                blocks = name_spans(lower,names)
                if blocks is None:
                    # An architectural boundary failure remains in the held denominator.
                    note = ""
                else:
                    first,second = (names[block[2]] for block in blocks)
                    x,y = typed
                    prefix = f"For {first} and {second}, "
                    if control == "order_matched":
                        note = prefix+f"the first role is {x}, and the second is {y}."
                    else:
                        note = prefix+f"the second role is {y}, and the first is {x}."
                        typed = (y,x)
            candidate = hypotheses(note,view["request"],names)
            truth = [x for x,(_,_,_) in enumerate(candidate) if candidate[x][0]==typed]
            sign_change = int(control=="order_crossed")
            if len(truth)>1 or (truth and candidate[truth[0]][1]!=(view["gold"]^sign_change)):
                raise ValueError("A declared source mapping differs from archived answer")
            observed += bool(truth)
            example.append((candidate,truth[0] if truth else -1,view["gold"]))
        raw.append(example)
    if not raw:
        raise ValueError("Empty authenticated source role")
    width = max(1,max(len(cell[0]) for group in raw for cell in group))
    q = np.zeros((len(raw),4,width,len(FEATURE_NAMES)),dtype=np.float64)
    slot = np.full((len(raw),4,width),-1,dtype=np.int64)
    pair = np.full((len(raw),4),-1,dtype=np.int64)
    gold = np.empty((len(raw),4),dtype=np.int64)
    for i,group in enumerate(raw):
        for v,(options,truth,answer) in enumerate(group):
            pair[i,v],gold[i,v] = truth,answer
            for k,(_,side,x) in enumerate(options):
                q[i,v,k]=x
                slot[i,v,k]=side
    return (torch.from_numpy(q),torch.from_numpy(slot),torch.from_numpy(pair),torch.from_numpy(gold)), {
        "role":name,"families":len(raw),"covers_word_pair_views":observed,
        "no_hypothesis_views":int((slot<0).all(axis=-1).sum()),"maximum_candidate_pairs":width}


def masses(score, mask):
    masked = score.masked_fill(~mask,-torch.inf)
    fixed = torch.full_like(score[..., :1],FALLBACK)
    return torch.logsumexp(torch.cat((masked,fixed),dim=-1),dim=-1)


def output(x, slot, weights):
    score = x@weights
    route = masses(score,slot==0)-masses(score,slot==1)
    return route,score


def losses(data, weights):
    x,slot,pair,gold = data
    route,choice = output(x,slot,weights)
    endpoint = F.softplus(-route*(1-2*gold)).mean()
    denom = masses(choice,slot>=0)
    picked = choice.gather(-1,pair.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    span = torch.where(pair>=0,denom-picked,torch.zeros_like(denom)).mean()
    return torch.stack((endpoint,span))


def outcome(score, gold):
    correct = score*gold > EPS
    return {"strict":float(correct.flatten(1).all(1).double().mean()),
            "point":float(correct.double().mean()), "nll":float(F.softplus(-score*gold).mean()),
            "mean_gold_margin":float((score*gold).mean())}


@torch.no_grad()
def measure(data, weights, rule):
    x,slot,pair,answer = data
    route, words = output(x,slot,weights)
    truth = 1-2*answer
    multiplier = torch.tensor(rule,dtype=torch.float64)
    oracle = torch.tensor([1.,-1.],dtype=torch.float64)
    target = truth.unsqueeze(-1)*oracle
    full = route.unsqueeze(-1)*multiplier
    winner = words.masked_fill(slot<0,-torch.inf)
    best = winner.max(-1,keepdim=True).values
    top_tie = ((best-winner).abs() < EPS).sum(-1)!=1
    match = (~top_tie)&(pair>=0)&(winner.argmax(-1)==pair)
    return {"full":outcome(full,target), "constant_rule":outcome(route.unsqueeze(-1).expand_as(full),target),
            "exchange_rule":outcome(-full,target), "remove_assignment":outcome(torch.zeros_like(full),target),
            "oracle_rule":outcome(route.unsqueeze(-1)*oracle,target),
            "oracle_assignment":outcome(truth.unsqueeze(-1)*multiplier,target),
            "strict_visible_pair":float(match.all(1).double().mean()),
            "point_visible_pair":float(match.double().mean()),
            "mean_route_margin":float((route*truth).mean()),
            "route_accuracy":float((route*truth>EPS).double().mean()),
            "mean_scores_by_view":(full*(truth[:,0,None,None])).mean(0).tolist()}


def training(args):
    _,panels=source(args.manifest,args.inputs)
    train,train_audit=genotype(panels["train"],"train")
    dev,dev_audit=genotype(panels["validation"],"validation")
    terms,coefficient=rules()
    rule=[rule_sign(terms,coefficient,text) for text in CHOICE]
    if not rule[0]>0>rule[1]:
        raise ValueError("Training rule decoder collapsed")
    rules_record={"vocab":terms,"coefficient":coefficient.tolist(),"cue_scores":rule}
    args.output.mkdir(mode=0o700)
    records={}
    for seed in SEEDS:
        generator=np.random.default_rng(seed)
        order=generator.integers(len(train[0]),size=(AGES[-1],16))
        initial=torch.from_numpy(generator.normal(0.,.03,len(FEATURE_NAMES)))
        for i,arm in enumerate(ARMS):
            weights=nn.Parameter(initial.clone())
            optimizer=torch.optim.AdamW([weights],lr=.025,weight_decay=.02)
            mask=torch.eye(2,dtype=torch.float64)[i]
            stages={}
            for age in range(AGES[-1]+1):
                if age in AGES:
                    stages[age]={"weights":weights.detach().tolist(),"development":measure(dev,weights,rule)}
                if age==AGES[-1]:
                    break
                batch=tuple(values[order[age]] for values in train)
                optimizer.zero_grad(set_to_none=True)
                (losses(batch,weights)@mask).backward()
                optimizer.step()
            records[f"{seed}:{arm}"]=stages
    lock=args.output/"fit.lock.json"
    lock.write_bytes(packed({"study":STUDY,"manifest":MANIFEST,"script_sha":sha(Path(__file__)),
         "feature_sha":sha(Path(__file__).with_name("features.py")),
         "train_geometry":train_audit,"development_geometry":dev_audit,
         "rule":rules_record,"records":records}))
    print(sha(lock),flush=True)


def grade(args):
    lock=signed(args.fit_lock,args.fit_lock_sha)
    if (lock["study"],lock["manifest"],lock["script_sha"],lock["feature_sha"])!=(
        STUDY,MANIFEST,sha(Path(__file__)),sha(Path(__file__).with_name("features.py"))):
        raise ValueError("Wrong sealed staged reader")
    rule=lock["rule"]["cue_scores"]
    _,panels=source(args.manifest,args.inputs)
    report={}
    for name in ("test","hotpot-unseen-train"):
        data,audit=genotype(panels[name],name)
        metrics={}
        for case,ages in lock["records"].items():
            metrics[case]={n:measure(data,torch.tensor(v["weights"],dtype=torch.float64),rule) for n,v in ages.items()}
        difference=[metrics[f"{seed}:span"]["128"]["full"]["strict"]
                    -metrics[f"{seed}:endpoint"]["128"]["full"]["strict"] for seed in SEEDS]
        estimates=np.asarray(difference)
        draws=np.random.default_rng(733611).integers(len(SEEDS),size=(20000,len(SEEDS)))
        stats={"span_minus_endpoint_by_seed":difference,"mean":float(estimates.mean()),
               "ci95":np.quantile(estimates[draws].mean(1),(.025,.975)).tolist()}
        control_report={}
        for control in ("order_matched","order_crossed"):
            constructed,coverage=genotype(panels[name],name,control=control)
            grades={case:measure(constructed,torch.tensor(ages["128"]["weights"],dtype=torch.float64),rule)
                    for case,ages in lock["records"].items()}
            control_report[control]={"geometry":coverage,"final_metrics":grades}
        report[name]={"geometry":audit,"metrics":metrics,"span_minus_endpoint":stats,
                      "ordering_controls":control_report}
    with args.output.open("xb") as file:
        file.write(packed({"study":STUDY,"fit_lock_sha":args.fit_lock_sha,"ages":AGES,
                           "rule":lock["rule"],"results":report}))
    print(sha(args.output),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    for mode in ("fit","held"):
        p=sub.add_parser(mode)
        for name in ("manifest","inputs","output"):
            p.add_argument(name,type=Path)
        if mode=="held":
            p.add_argument("fit_lock",type=Path)
            p.add_argument("fit_lock_sha")
    args=parser.parse_args()
    (training if args.mode=="fit" else grade)(args)
