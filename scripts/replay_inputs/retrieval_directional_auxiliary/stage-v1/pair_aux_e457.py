"""Exact matched pair roster and stock bilinear directional auxiliary."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations, product

import numpy as np
import torch
from torch.nn.functional import softplus

from e424_io import digest, encode, need, pin
from e424_model import Panel, Ranker, TRUE, positive_nll, rng, torch_policy, update_tape


PROTOCOL='39d7667a7f7cfe619b6d26c157149c4fe87dd10c47c106d121b54978e4b3b3b2'
MODES=('ordinary','genuine','sham')
WEIGHT=.5
PAIR_LIMITS={'fit':384,'tuning':96}


@dataclass(frozen=True)
class Pair:
    component: str
    document: str
    first: int
    second: int
    genuine: tuple[int,int]
    sham: tuple[int,int]


def hierarchy(stage,*args):
    return digest(encode([PROTOCOL,stage,*args]))


def same_list(corpus,first,second):
    l0,h0=corpus.offsets[first:first+2]
    l1,h1=corpus.offsets[second:second+2]
    return np.array_equal(corpus.kref[l0:h0],corpus.kref[l1:h1])


def matched_witnesses(corpus,component,document,first,second):
    start,end=corpus.offsets[first:first+2]
    size=end-start
    keys=corpus.kref[start:end]
    x,y=map(set,(corpus.supports[first],corpus.supports[second]))
    a,b=sorted(x-y),sorted(y-x)
    any_gold=x|y
    gold_refs={int(keys[i]) for i in any_gold}
    buckets=[min(4,5*j//size) for j in range(size)]
    controls=defaultdict(list)
    for j in range(size):
        if j not in any_gold and int(keys[j]) not in gold_refs:
            controls[buckets[j]].append(j)
    order=lambda item,stage: (hierarchy(stage,component,document,first,second,item),item)
    for g in sorted(product(a,b),key=lambda item:order(item,'genuine-key-order')):
        ga,gb=g
        if keys[ga]==keys[gb]:
            continue
        viable=((s,t) for s,t in product(controls[buckets[ga]],controls[buckets[gb]]) if keys[s]!=keys[t])
        sham=min(viable,key=lambda item:order(item,'sham-key-order'),default=None)
        if sham is not None:
            return Pair(component,document,first,second,g,sham)
    return None


def select_train_pairs(corpus,document_of_query):
    """Select one shape-matched witness from each eligible, original source component."""
    n=corpus.scope.questions
    need(corpus.scope.role in PAIR_LIMITS and corpus.groups is not None and corpus.supports is not None
         and len(corpus.groups)==len(corpus.supports)==len(document_of_query)==n and n>0,
         'e457-original-training-role-and-owner-document-map')
    documents=defaultdict(list)
    for i,(group,doc,gold) in enumerate(zip(corpus.groups,document_of_query,corpus.supports,strict=True)):
        width=corpus.offsets[i+1]-corpus.offsets[i]
        need(pin(group) and pin(doc) and len(gold)>0 and tuple(sorted(set(gold)))==gold
             and all(0<=z<width for z in gold),'e457-strict-authenticated-label-and-document-coordinates')
        documents[doc].append(i)
    options=defaultdict(list)
    for name,rows in documents.items():
        groups={corpus.groups[i] for i in rows}
        need(len(groups)==1 and all(same_list(corpus,rows[0],i) for i in rows),'e457-one-exact-inventory-per-original-document')
        (group,)=groups
        options[group].extend((name,i,j) for i,j in combinations(rows,2) if corpus.qref[i]!=corpus.qref[j])
    result=[]
    for group,roster in sorted(options.items()):
        for name,i,j in sorted(roster,key=lambda r:(hierarchy('component-pair-order',group,*r),r)):
            pick=matched_witnesses(corpus,group,name,i,j)
            if pick is not None:
                result.append(pick)
                break
    return tuple(result),{'role':corpus.scope.role,'ordinary_queries':n,'unique_source_components':len(set(corpus.groups)),
                          'qualified_pairs':len(result),'native_floor':PAIR_LIMITS[corpus.scope.role],
                          'native_source_floor_met':len(result)>=PAIR_LIMITS[corpus.scope.role],
                          'private_pair_commitment_sha256':digest(encode([asdict(p) for p in result]))}


def validate_pair(corpus,w,document_of_query):
    left,right,s,t=w.first,w.second,*w.sham
    need(left<right and same_list(corpus,left,right) and corpus.qref[left]!=corpus.qref[right]
         and corpus.groups[left]==corpus.groups[right]==w.component
         and document_of_query[left]==document_of_query[right]==w.document,
         'e457-paired-authenticated-source')
    a,b=map(set,(corpus.supports[left],corpus.supports[right]))
    ga,gb=w.genuine
    start,end=corpus.offsets[left:left+2]
    keys=corpus.kref[start:end]
    size=end-start
    nbin=lambda k:min(4,5*k//size)
    need(ga in a-b and gb in b-a and s not in a|b and t not in a|b
         and 0<=s<size and 0<=t<size and len(set(keys[[ga,gb,s,t]]))==4
         and set(keys[[s,t]]).isdisjoint(keys[sorted(a|b)])
         and (nbin(ga),nbin(gb))==(nbin(s),nbin(t)),'e457-fixed-exposure-position-matched-non-gold-carriers')


def paired_tape(num,steps,batch,seed):
    need(type(num) is int and num>=batch>0 and steps>0,'e457-fixed-pair-batch-sampling-capacity')
    random=rng(seed,'e457-complete-pair-order')
    rows=np.concatenate([random.permutation(num) for _ in range((steps*batch+num-1)//num)])[:steps*batch]
    return rows.reshape(steps,batch)


def paired_tensors(panel,rows,witnesses,mode):
    need(mode in MODES,'e457-registered-training-arm')
    rows=[witnesses[i] for i in rows]
    takes=np.array([(r.first,r.second) for r in rows],np.int64)
    slots=np.array([r.genuine if mode=='genuine' else r.sham for r in rows],np.int64)
    c=panel.corpus
    qref=c.qref[takes]
    kref=c.kref[c.offsets[takes[:,0],None]+slots]
    q=panel.queries[torch.as_tensor(qref,device=panel.device)]
    k=panel.keys[torch.as_tensor(kref,device=panel.device)]
    return q[:,0]-q[:,1], k[:,0]-k[:,1]


def paired_gap(model,dq,dk):
    need(model.arm==TRUE and dq.ndim==2 and dq.shape==dk.shape,'e457-shared-bilinear-bias-free-gap')
    kinds=torch.zeros((len(dq),1),dtype=torch.uint8,device=dq.device)
    return .5*model(dq,dk[:,None,:],kinds)[:,0]


def losses(model,ordinary,dq,dk,mode):
    need(mode in MODES,'e457-exact-loss-arm')
    q,k,kinds,live,positive=ordinary
    point=positive_nll(model(q,k,kinds),live,positive)
    pair=softplus(-paired_gap(model,dq,dk)).mean()
    coefficient=0. if mode=='ordinary' else WEIGHT
    return point+coefficient*pair, point,pair


@dataclass(frozen=True)
class GeneratedCell:
    arm: str
    seed: int
    ordinary_queries_exposed: int
    pair_contrasts_exposed: int
    ordinary_tape_sha256: str
    pair_tape_sha256: str
    starting_weights_sha256: str
    updates: int
    ordinary_loss_initial: float
    ordinary_loss_last: float
    auxiliary_loss_initial: float
    auxiliary_loss_last: float
    total_loss_initial: float
    total_loss_last: float


def generated_fit(corpus,witnesses,mode,seed,config,pair_batch):
    """Explicitly generated-only mini executor to test the matched training mechanism."""
    need(corpus.scope.role=='fit' and corpus.scope.source=='e457-generated-fixed-split-v1',
         'e457-generated-fit-driver-has-no-native-path')
    torch_policy()
    panel=Panel(corpus,'cpu')
    model=Ranker(TRUE,seed,config,'cpu')
    init=digest(b''.join(w.tobytes() for w in model.checkpoint().values()))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.98),eps=1e-8,weight_decay=.01,foreach=False,fused=False)
    tape=update_tape(corpus.scope.questions,config,seed)
    pairs=paired_tape(len(witnesses),len(tape),pair_batch,seed)
    endpoints=[]
    for j,(ordinary,auxiliary) in enumerate(zip(tape,pairs,strict=True)):
        opt.zero_grad(set_to_none=True)
        full=panel.training_batch(ordinary,corpus.supports)
        diff=paired_tensors(panel,auxiliary,witnesses,mode)
        results=losses(model,full,*diff,mode)
        need(all(bool(torch.isfinite(x)) for x in results),'e457-finite-matched-training-objective')
        results[0].backward()
        opt.step()
        if j==0 or j==len(tape)-1:
            endpoints.append(tuple(float(v.detach()) for v in results))
    initial,final=endpoints
    stats=GeneratedCell(mode,seed,sum(map(len,tape)),int(pairs.size),digest(encode([x.tolist() for x in tape])),
                        digest(encode(pairs.tolist())),init,len(tape),initial[1],final[1],initial[2],final[2],initial[0],final[0])
    return model,asdict(stats)
