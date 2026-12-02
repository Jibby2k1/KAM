"""Fit-only shared target weight allocation for the unchanged rank16 likelihood."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F
from itertools import combinations

import numpy as np
import torch

from e424_io import digest, encode, need, pin
from e424_model import Panel, Ranker, Schedule, TRUE, positive_nll, torch_policy, update_tape


SEEDS=(451013,451031,451043,451057,451069)
REGISTERED=replace(Schedule(),seeds=SEEDS)
MODES=('ordinary','balanced','swap')
PROTOCOL='ca6a91c1af7b547f74b4cf6e9202e87ba358677621edcb5f5b599d2bf1470eed'


@dataclass(frozen=True)
class Twin:
    component: str
    document: str
    first: int
    second: int
    common: tuple[int,...]
    arities: tuple[int,int]

    @property
    def native(self):
        r=len(self.common)
        return tuple(F(r,p) for p in self.arities)

    @property
    def balanced(self):
        a,b=self.native
        mid=(a+b)/2
        return mid,mid

    @property
    def swapped(self):
        return self.native[::-1]


def key(c,doc,p,q):
    return digest(encode([PROTOCOL,'fit-twin-choice',c,doc,p,q]))


def proposed(corp,docs,normalized):
    """One immutable structurally informative candidate from each original component."""
    n=corp.scope.questions
    need(corp.scope.role in ('fit','tuning') and corp.groups is not None and corp.supports is not None
         and len(docs)==len(corp.groups)==len(corp.supports)==n and type(normalized) is np.ndarray
         and normalized.dtype==np.dtype('S32') and normalized.shape==corp.kref.shape,
         'e474 fit/tune original document and normalized sentence coordinates only')
    by_document=defaultdict(list)
    for i,(place,c,t) in enumerate(zip(docs,corp.groups,corp.supports,strict=True)):
        need(pin(place) and pin(c) and bool(t) and t==tuple(sorted(set(t)))
             and all(0<=j<corp.offsets[i+1]-corp.offsets[i] for j in t),
             'e474 finite original support ordinals and opaque train roles')
        by_document[place].append(i)
    options=defaultdict(list)
    for doc,rows in by_document.items():
        (first,)=rows[:1]
        lo,hi=corp.offsets[first:first+2]
        keys=corp.kref[lo:hi]
        norms=normalized[lo:hi]
        component=corp.groups[first]
        for row in rows:
            a,b=corp.offsets[row:row+2]
            need(np.array_equal(keys,corp.kref[a:b]) and np.array_equal(norms,normalized[a:b])
                 and corp.groups[row]==component,'e474 identical complete original physical document inventory')
        for first,second in combinations(rows,2):
            if corp.qref[first]==corp.qref[second]:
                continue
            a,b=map(set,(corp.supports[first],corp.supports[second]))
            shared=a&b
            l,r=a-b,b-a
            if not (shared and l and r and len(a)!=len(b) and len(keys)-len(a|b)>=2):
                continue
            if set(keys[sorted(l)])&set(keys[sorted(r)]) or set(norms[sorted(l)])&set(norms[sorted(r)]):
                continue
            options[component].append(Twin(component,doc,first,second,tuple(sorted(shared)),(len(a),len(b))))
    chosen=tuple(min(arr,key=lambda x:(key(x.component,x.document,x.first,x.second),x.document,x.first,x.second))
                 for _,arr in sorted(options.items()))
    need(len({t.component for t in chosen})==len(chosen),'e474 exactly one allowed pair per original component')
    return chosen,{'role':corp.scope.role,'ordinary_endpoints':n,'original_components':len(set(corp.groups)),
                   'eligible_components':len(chosen),'chosen_private_coordinate_sha256':digest(encode([asdict(t) for t in chosen])),
                   'required_native_floor':200 if corp.scope.role=='fit' else 64}


@dataclass(frozen=True)
class Weights:
    shared: np.ndarray
    balance_delta: np.ndarray
    twins: tuple[Twin,...]

    def deltas(self,arm):
        need(arm in MODES,'e474 exact registered weighting arm')
        if arm=='ordinary':
            return np.zeros_like(self.balance_delta)
        return self.balance_delta if arm=='balanced' else self.balance_delta*np.float32(2.)


def weights(corpus,twins):
    need(corpus.scope.role=='fit','e474 no target reweighting in tuning or held')
    shared=np.zeros(len(corpus.kref),np.bool_)
    delta=np.zeros(corpus.scope.questions,np.float32)
    visited=set()
    components=set()
    for t in twins:
        a,b=t.first,t.second
        need(a<b and a not in visited and b not in visited and t.component not in components,
             'e474 a single source twin or unchanged list per fit endpoint')
        visited.update((a,b))
        components.add(t.component)
        actual=tuple(corpus.supports[row] for row in (a,b))
        m,n=map(set,actual)
        need(tuple(sorted(m&n))==t.common and m-n and n-m and tuple(map(len,actual))==t.arities,
             'e474 private shared-key weights preserve exact existing support')
        native=t.native
        for p in (t.balanced,t.swapped):
            need(sum(native)==sum(p) and all(0<r<1 for r in p),'e474 exactly retained positive support mass')
        new=t.balanced
        eps=np.float32(float(new[0]-native[0]))
        need(eps!=0,'e474 informative unequal original positive mass')
        delta[a],delta[b]=eps,-eps
        for row in (a,b):
            shared[corpus.offsets[row]+np.asarray(t.common)]=True
    return Weights(shared,delta,tuple(twins))


def packed_batch(panel,rows,plan,delta):
    offset,valid=panel.coordinates(rows)
    positive=np.zeros_like(valid)
    for j,row in enumerate(rows):
        positive[j,panel.corpus.supports[row]]=True
    common=plan.shared[offset]&valid
    need(not np.any(common&~positive),'e474 mask cannot introduce held or novel positives')
    q,k,kind=panel.features(rows,offset)
    transfer=lambda values:torch.as_tensor(values,device=panel.device)
    return q,k,kind,transfer(valid),transfer(positive),transfer(common),transfer(delta[rows])


def reweighted_nll(scores,live,positive,common,shift):
    """Apply a shared-vs-exclusive mass transfer to the exact uniform stock reduction."""
    logp=torch.log_softmax(scores.masked_fill(~live,-torch.inf),dim=-1)
    stock=-logp.masked_fill(~positive,0).sum(-1)/positive.sum(-1)
    exclusive=positive&~common
    s_mean=-logp.masked_fill(~common,0).sum(-1)/common.sum(-1).clamp_min(1)
    x_mean=-logp.masked_fill(~exclusive,0).sum(-1)/exclusive.sum(-1).clamp_min(1)
    return (stock+shift*(s_mean-x_mean)).mean()


def exposure(plan,tape):
    visits=np.bincount(np.concatenate(tape),minlength=len(plan.balance_delta))
    report={}
    unequal=0
    for arm in MODES:
        total=F(0)
        for t in plan.twins:
            n1,n2=map(int,visits[[t.first,t.second]])
            original=t.native
            mass=original if arm=='ordinary' else t.balanced if arm=='balanced' else t.swapped
            total+=n1*mass[0]+n2*mass[1]
            if arm=='ordinary':
                unequal+=n1!=n2
        report[arm]=total
    need(report['swap']-report['ordinary']==2*(report['balanced']-report['ordinary']),
         'e474 exact common exposure control identity')
    return {'shared_mass_on_selected_twin_endpoints':{a:str(v) for a,v in report.items()},
            'changed_vs_native':{a:str(v-report['ordinary']) for a,v in report.items()},
            'unbalanced_visited_twin_endpoint_pairs':unequal,'optimizer_updates':len(tape),
            'ordinary_endpoint_exposures':int(visits.sum()),'ordered_tape_sha256':digest(encode([b.tolist() for b in tape]))}


def generated_training(corpus,plan,arm,seed):
    """Generated-only smoke under the stock parameter geometry and selected tape primitive."""
    need(corpus.scope.source=='e474-generated-v1' and corpus.scope.role=='fit' and seed in SEEDS and arm in MODES,
         'e474 generated-only training driver')
    torch_policy()
    schedule=replace(REGISTERED,ages=(3,))
    panel=Panel(corpus,'cpu')
    model=Ranker(TRUE,seed,schedule,'cpu')
    initial=digest(b''.join(x.tobytes() for x in model.checkpoint().values()))
    tape=update_tape(corpus.scope.questions,schedule,seed)
    delta=plan.deltas(arm)
    optim=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.98),eps=1e-8,weight_decay=.01,foreach=False,fused=False)
    trace=[]
    for select in tape:
        q,k,kind,live,pos,shared,shift=packed_batch(panel,select,plan,delta)
        optim.zero_grad(set_to_none=True)
        score=model(q,k,kind)
        loss=reweighted_nll(score,live,pos,shared,shift)
        base=positive_nll(score,live,pos)
        if arm=='ordinary':
            need(torch.equal(loss,base),'e474 generated uniform likelihood replays exactly')
        loss.backward()
        need(all(bool(torch.isfinite(v.grad).all()) for v in model.parameters()),'e474 finite generated gradients')
        optim.step()
        trace.append({'loss':float(loss.detach()),'stock_at_same_current_weights':float(base.detach())})
    state=digest(b''.join(x.tobytes() for x in model.checkpoint().values()))
    return {'seed':seed,'arm':arm,'initial_sha256':initial,'final_sha256':state,'trace':trace,'mass_exposure':exposure(plan,tape)}
