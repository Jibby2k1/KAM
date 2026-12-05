"""Compare two correspondence supports with an identical learned affine scorer."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations, product
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from features import name_spans, proximity, tokens
from prepare import MANIFEST, packed, sha, signed, source
from prepare_kam_evidence_binding import templates
from run import AGES, EPS, SEEDS, masses

STUDY = "kam-order-flexible-binding-v1"
LAYOUTS = ("monotone", "flexible")
ORDINAL = {"first":0, "second":1, "former":0, "latter":1}
FIELDS = ("bias", "distance", "same_clause", "same_side_of_name", "after_names",
          "ordinal_match", "ordinal_conflict", "repeat_left", "repeat_right",
          "relative_gap", "nearest", "punctuation_after")
ROLE_WORDS = {frame.key:frame.roles for group in templates().values() for frame in group}


def passage(form, names, words, order, edit="none"):
    if form in ("fit_role_first", "fit_name_first", "held_named"):
        render = {
            "fit_role_first": "{word} work goes to {name}",
            "fit_name_first": "{name} receives {word} work",
            "held_named": "Responsibility for {word} now rests, for this copy of the list, with {name}",
        }[form]
        return "; ".join(render.format(name=names[i],word=words[i]) for i in order)+"."
    if form not in ("fit_ordinal", "held_ordinal"):
        raise ValueError("Unknown evidence form")
    mentions = ("first", "second") if form == "fit_ordinal" or edit == "sham" else ("former", "latter")
    if edit=="exchange":
        mentions = mentions[::-1]
    if form=="fit_ordinal":
        return f"{names[0]} and {names[1]}. "+"; ".join(
            f"The {mentions[i]} is assigned {words[i]} work" for i in order)+"."
    return f"Consider {names[0]} and {names[1]}. "+"; ".join(
        f"The {words[i]} responsibility falls under the {mentions[i]}" for i in order)+"."


def local_ordinals(note, index, used):
    boundaries={";",".","!","?","\n"}
    left=index
    while left and note[left-1] not in boundaries:
        left-=1
    right=index+1
    while right<len(note) and note[right] not in boundaries:
        right+=1
    return {ORDINAL[note[i]] for i in range(left,right) if i not in used and note[i] in ORDINAL}


def options(text, query, names):
    words=tokens(text)
    request=set(tokens(query))
    blocks=name_spans(words,names)
    if blocks is None:
        return []
    used={i for start,stop,_ in blocks for i in range(start,stop)}
    counts=Counter(words)
    eligible=[i for i,word in enumerate(words) if i not in used and word.isalnum() and counts[word]==1]
    ordinal={i:local_ordinals(words,i,used) for i in eligible}
    same_clause={}
    distance={}
    for index,slot in product(eligible,range(2)):
        distance[index,slot]=proximity(index,blocks[slot])
        lo,hi=sorted((index,blocks[slot][0]))
        same_clause[index,slot]=not any(word in ";.!?\n" for word in words[lo+1:hi])
    candidates=[]
    for a,b in combinations(eligible,2):
        match=(words[a] in request,words[b] in request)
        if match[0]==match[1]:
            continue
        for reversal in range(2):
            mapped=((a,reversal),(b,1-reversal))
            da,db=(distance[key] for key in mapped)
            x=(1., -math.log1p((abs(da)+abs(db))/2),
               sum(same_clause[key] for key in mapped)/2,
               float((da<0)==(db<0)), (int(da>0)+int(db>0))/2,
               sum(ordinal[i]=={j} for i,j in mapped)/2,
               sum(ordinal[i]=={1-j} for i,j in mapped)/2,
               float(a>0 and words[a-1]==words[b-1]),
               float(b+1<len(words) and words[a+1]==words[b+1]),
               -math.log1p(abs(da-db)),
               sum(abs(distance[i,j])<=abs(distance[i,1-j]) for i,j in mapped)/2,
               sum(i+1<len(words) and words[i+1] in ";.!?," for i,j in mapped)/2)
            sid=blocks[mapped[0 if match[0] else 1][1]][2]
            candidates.append(((words[a],words[b]),sid,reversal,x))
    return candidates


def panel(families, forms, edit="none"):
    cases=[]
    for family in families:
        views=sorted(family["views"],key=lambda v:(v["role"],v["assignment"]))
        if [(v["role"],v["assignment"]) for v in views]!=list(product(range(2),repeat=2)):
            raise ValueError("Original quartet is incomplete")
        expected=ROLE_WORDS[family["family"]]
        names=[article["name"] for article in family["keys"]]
        cells=[]
        for form,order,view in product(forms,((0,1),(1,0)),views):
            cue=expected[view["role"]]
            other=expected[1-view["role"]]
            raw_words=tokens(view["note"])
            request=tokens(view["request"])
            if raw_words.count(cue)!=1 or raw_words.count(other)!=1 or cue not in request or other in request:
                raise ValueError("Original typed role differs from visible note or request")
            gold=view["gold"]
            target=(cue,other) if gold==0 else (other,cue)
            text=passage(form,names,target,order,edit)
            gold=gold^int(edit=="exchange")
            correct_order=target[order[0]],target[order[1]]
            candidates=options(text,view["request"],names)
            exact=[i for i,row in enumerate(candidates) if row[:2]==(correct_order,gold)]
            if len(exact)>1:
                raise ValueError("More than one exact typed hypothesis")
            cells.append((candidates,exact[0] if exact else -1,gold))
        cases.append(cells)
    n=len(cases)
    width=max(1,max(len(candidates) for row in cases for candidates,_,_ in row))
    shape=(n,len(forms),2,4)
    feature=np.zeros((*shape,width,len(FIELDS)))
    slot=np.full((*shape,width),-1)
    rev=np.full_like(slot,-1)
    typed=np.full(shape,-1)
    gold=np.empty(shape,dtype=np.int64)
    for i,row in enumerate(cases):
        for adjacent,(candidates,t,g) in enumerate(row):
            cell=(i,*np.unravel_index(adjacent,shape[1:]))
            typed[cell],gold[cell]=t,g
            for j,(_,s,r,x) in enumerate(candidates):
                feature[cell+(j,)]=x
                slot[cell+(j,)]=s
                rev[cell+(j,)]=r
    return tuple(torch.from_numpy(value) for value in (feature,slot,rev,typed,gold))


def scores(data, weights, arm, removed):
    x,slot,rev,typed,gold=data
    scores=x@(weights*removed)
    allowed=(slot>=0) & ((rev==0) if arm=="monotone" else (rev>=0))
    route=masses(scores,allowed&(slot==0))-masses(scores,allowed&(slot==1))
    return scores,allowed,route


def loss(data, weights, arm, ones):
    _,_,_,typed,gold=data
    logits,allowed,route=scores(data,weights,arm,ones)
    # Both layouts receive the same supervised endpoint and typed losses. When
    # the exact orientation is structurally impossible, only the endpoint applies.
    indices=typed.clamp(min=0).unsqueeze(-1)
    observed=(typed>=0)&allowed.gather(-1,indices).squeeze(-1)
    exact=logits.gather(-1,indices).squeeze(-1)
    return (F.softplus(-route*(1-2*gold))+
            torch.where(observed,masses(logits,allowed)-exact,0)).mean()


@torch.no_grad()
def measure(data,weights,arm,removed):
    _,slot,rev,typed,gold=data
    logits,allowed,route=scores(data,weights,arm,removed)
    right=route*(1-2*gold)>EPS
    indices=typed.clamp(min=0)
    candidate=logits.gather(-1,indices.unsqueeze(-1)).squeeze(-1)
    other=logits.gather(-1,(indices^1).clamp(max=logits.shape[-1]-1).unsqueeze(-1)).squeeze(-1)
    picked=(typed>=0)&allowed.gather(-1,indices.unsqueeze(-1)).squeeze(-1)
    exact=(picked & (logits.masked_fill(~allowed,-torch.inf).max(-1).values-candidate<EPS) &
           (((logits-candidate.unsqueeze(-1)).abs()<EPS)&allowed).sum(-1).eq(1))
    return {
        "both_orders":right.all(dim=(-1,-2)).double().mean(0).tolist(),
        "strict_by_order":right.all(-1).double().mean(0).tolist(),
        "point_by_order":right.double().mean(dim=(0,3)).tolist(),
        "exact_hypothesis":exact.all(dim=(-1,-2)).double().mean(0).tolist(),
        "missing_typed":(typed<0).sum(dim=(0,2,3)).tolist(),
        "mean_two_hypothesis_scores":[
            [torch.mean(value[:,f][(typed[:,f]>=0)&(typed[:,f]%2==reversal)]).item()
             if ((typed[:,f]>=0)&(typed[:,f]%2==reversal)).any() else None
             for value in (candidate,other)]
            for f,reversal in product(range(typed.shape[1]),range(2))],
        "mean_route_margin":(route*(1-2*gold)).mean(dim=(0,3)).tolist(),
    },route


def weights_mask(columns=()):
    mask=torch.ones(len(FIELDS),dtype=torch.float64)
    for name in columns:
        mask[FIELDS.index(name)]=0
    return mask


def study(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    _,panels=source(args.manifest,args.inputs)
    ones=weights_mask()
    signature={"study":STUDY,"manifest":MANIFEST,"script":sha(Path(__file__))}
    if args.phase=="fit":
        forms=("fit_role_first","fit_name_first")
        if not args.named_only:
            forms+=("fit_ordinal",)
        fit=panel(panels["train"],forms)
        dev=panel(panels["validation"],forms)
        records={}
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            batches=rng.integers(len(fit[0]),size=(AGES[-1],16))
            initial=torch.from_numpy(rng.normal(0.,.03,len(FIELDS)))
            for arm in LAYOUTS:
                weight=torch.nn.Parameter(initial.clone())
                optimizer=torch.optim.AdamW([weight],lr=.025,weight_decay=.02)
                history={}
                for step in range(AGES[-1]+1):
                    if step in AGES:
                        history[step]={"weight":weight.detach().tolist(),
                                       "dev":measure(dev,weight,arm,ones)[0]}
                    if step<AGES[-1]:
                        batch=tuple(value[batches[step]] for value in fit)
                        optimizer.zero_grad(set_to_none=True)
                        loss(batch,weight,arm,ones).backward()
                        optimizer.step()
                records[f"{seed}:{arm}"]=history
        result={**signature,"records":records,"fields":FIELDS,"fit_forms":forms}
    else:
        lock=signed(args.lock,args.lock_sha)
        if any(lock.get(key)!=val for key,val in signature.items()):
            raise ValueError("Unregistered fit lock")
        result={**signature,"fit_lock":args.lock_sha,"fit_forms":lock["fit_forms"],"roles":{}}
        for role in ("hotpot-unseen-train","test"):
            forms=("held_ordinal","held_named")
            baseline=panel(panels[role],forms)
            changed={edit:panel(panels[role],forms[:1],edit) for edit in ("sham","exchange")}
            flow={}
            changes={}
            for key,record in lock["records"].items():
                _,arm=key.split(":")
                flow[key]={age:measure(baseline,torch.tensor(row["weight"],dtype=torch.float64),arm,ones)[0]
                           for age,row in record.items()}
                final=torch.tensor(record[str(AGES[-1])]["weight"],dtype=torch.float64)
                _,route=measure(baseline,final,arm,ones)
                changes[key]={}
                for label,rows in changed.items():
                    metrics,current=measure(rows,final,arm,ones)
                    original=route[:,:1]
                    sign_agrees=original*current*(1 if label=="sham" else -1)>EPS
                    changes[key][label]={**metrics,"strict_direction":sign_agrees.all(dim=(-1,-2)).double().mean().item()}
                for label,columns in (("remove_ordinal",("ordinal_match","ordinal_conflict")),
                                      ("remove_local",("distance","same_clause"))):
                    changes[key][label]=measure(baseline,final,arm,weights_mask(columns))[0]
            final=flow
            paired=np.array([final[f"{seed}:flexible"][str(AGES[-1])]["both_orders"][0]-
                             final[f"{seed}:monotone"][str(AGES[-1])]["both_orders"][0] for seed in SEEDS])
            draws=np.random.default_rng(733624).integers(len(SEEDS),size=(20000,len(SEEDS)))
            result["roles"][role]={"families":len(panels[role]),"forms":forms,"flow":flow,"changes":changes,
                                   "delta":float(paired.mean()),"per_seed":paired.tolist(),
                                   "ci95":np.quantile(paired[draws].mean(1),[.025,.975]).tolist()}
    with args.output.open("xb") as handle:
        handle.write(packed(result))
    print(sha(args.output),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","held"))
    for name in ("manifest","inputs","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--named-only", action="store_true", help="Train without the ordinal sentence form")
    parser.add_argument("--lock",type=Path)
    parser.add_argument("--lock-sha")
    study(parser.parse_args())
