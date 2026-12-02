"""Small deterministic address score on blind native operands."""
from dataclasses import dataclass
from hashlib import sha256
from math import sqrt

import numpy as np
import torch
from torch.nn import functional as F

from source_e377 import BITS, LAYOUT, require

SCALE = sqrt(8)
STRICT_MARGIN = 1e-5
LAMBDAS = (1e-4,1e-2,1.0)
KINDS = ("actual","query_only","key_mismatch","first_block")
GRAD_NORM_MAX = 1e-6


class ProbeConvergenceError(ValueError):
    def __init__(self,summary):
        self.summary = tuple(summary)
        super().__init__("E377_fixed_optimizer_grid_incomplete")


@dataclass(frozen=True)
class Readout:
    coefficients: np.ndarray
    ridge: float
    fit_summary: tuple

    def predict(self,features):
        return np.einsum("...jp,p->...j",features,self.coefficients,optimize=False)

    def differential_margin_bound(self,features):
        """All ordered pairs bounded using the winning row's maximum design difference."""
        span = np.linalg.norm(features[..., :,None,:]-features[...,None,:,:],axis=-1).max()
        return float(span*next(x["solution_l2_bound"] for x in self.fit_summary if x["ridge"]==self.ridge))


def check_operands(q,k):
    require(q.dtype==k.dtype==np.float64 and q.shape[-1:]==(8,)
            and k.shape==(*q.shape[:-1],6,8) and np.isfinite(q).all() and np.isfinite(k).all(),
            "E377_probe_only_frozen_binary64_q_and_keys")


def design(q,k,query_only=False):
    check_operands(q,k)
    if query_only:
        mapped = np.einsum("...u,jv->...juv",q,np.eye(6,dtype=np.float64))
        return mapped.reshape(*q.shape[:-1],6,48)
    mapped = SCALE * np.einsum("...u,...jv->...juv",q,k)
    return mapped.reshape(*q.shape[:-1],6,64)


def raw_dot(q,k):
    check_operands(q,k)
    return SCALE*np.einsum("...u,...ju->...j",q,k)


def target_classes(positions):
    address = np.searchsorted(np.asarray(BITS),positions)
    require(np.all(address<len(BITS)) and np.array_equal(np.asarray(BITS)[address],positions),
            "E377_scorer_target_slot_not_an_allowed_key")
    return address.astype(np.int64,copy=False)


def derangement(role,components,ordinals):
    n = len(components)
    require(role in ("fixture","probe_fit","calibration","final_literal")
            and n>=2 and components.shape==ordinals.shape==(n,)
            and len(set(zip(components,ordinals,strict=True)))==n, "E377_bad_mismatch_grouped_roster")
    def salt(i):
        c,o = (int(a[i]) for a in (components,ordinals))
        return sha256(f"kam-e377-mismatched-key-v1/{role}/{c}/{o}".encode("ascii")).digest()
    order = sorted(range(n),key=salt)
    # One cycle over whole base contexts. Slot and relative layout indices are unchanged.
    partners = np.empty(n,dtype=np.int64)
    for left,right in zip(order,(*order[1:],order[0]),strict=True):
        partners[left]=right
    require(len(np.unique(partners))==n and np.all(partners!=np.arange(n)),
            "E377_mismatch_not_a_complete_derangement")
    return partners


def choose(scores):
    require(scores.shape[-1:]==(6,) and scores.dtype==np.float64 and np.isfinite(scores).all(),
            "E377_nonfinite_or_incomplete_address_scores")
    top = np.argmax(scores,axis=-1)
    best_two = np.partition(scores,-2,axis=-1)[...,-2:]
    margin = best_two[...,1]-best_two[...,0]
    winner = np.where(margin>STRICT_MARGIN,top,-1)
    return winner,margin


def hard_positions(scores):
    winner,_ = choose(scores)
    return np.where(winner<0,-1,np.asarray(BITS,dtype=np.int64)[winner])


def nll_numpy(score,target):
    require(target.shape==score.shape[:-1] and np.all((target>=0)&(target<6)), "E377_address_label_dimensions")
    mx = score.max(axis=-1,keepdims=True)
    return ((np.log(np.exp(score-mx).sum(axis=-1))+mx[...,0])
            - np.take_along_axis(score,target[...,None],axis=-1)[...,0])


def fit_readout(features,target,cal_features,cal_target):
    require(torch.get_num_threads()==1 and features.dtype==cal_features.dtype==np.float64
            and features.shape[-2:]==cal_features.shape[-2:] and features.shape[-2:][0]==6
            and features.shape[-1] in (48,64) and target.shape==features.shape[:-2]
            and cal_target.shape==cal_features.shape[:-2] and np.isfinite(features).all()
            and np.isfinite(cal_features).all() and np.all((target>=0)&(target<6))
            and np.all((cal_target>=0)&(cal_target<6)), "E377_CPU_readout_design_or_target_scope")
    p = features.shape[-1]
    x = torch.from_numpy(np.ascontiguousarray(features)).view(-1,p)
    y = torch.from_numpy(np.ascontiguousarray(target,dtype=np.int64)).reshape(-1)
    centered = x.view(-1,6,p)
    centered = (centered-centered.mean(dim=1,keepdim=True)).reshape(-1,p)
    eigen,axes = torch.linalg.eigh((centered.T @ centered)/len(centered))
    entries = []
    values = []
    for ridge in LAMBDAS:
        # Deterministic whitening by the address-loss Hessian at the common zero
        # initialization plus ridge. The objective and audit stay in raw W/U units.
        transform = (axes*(eigen.clamp_min(0)+ridge).rsqrt()) @ axes.T
        fit_x = x @ transform
        z = torch.zeros(p,dtype=torch.float64,requires_grad=True)
        opt = torch.optim.LBFGS([z],lr=1,max_iter=250,max_eval=500,tolerance_grad=1e-10,
                                tolerance_change=1e-16,history_size=20,line_search_fn="strong_wolfe")
        def evaluate():
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy((fit_x @ z).reshape(-1,6),y)+ridge*.5*(transform @ z).square().sum()
            loss.backward()
            return loss
        opt.step(evaluate)
        coef = (transform @ z.detach()).requires_grad_(True)
        raw_loss = F.cross_entropy((x @ coef).reshape(-1,6),y)+ridge*.5*coef.square().sum()
        objective = float(raw_loss.detach())
        grad = float(torch.autograd.grad(raw_loss,coef)[0].norm())
        value = coef.detach().numpy().copy()
        score = np.einsum("...jp,p->...j",cal_features,value,optimize=False)
        nll = float(nll_numpy(score,cal_target).mean())
        require(np.isfinite([objective,grad,nll]).all(), "E377_optimizer_nonfinite")
        values.append(value)
        entries.append({"ridge":ridge,"gradient_l2":grad,"solution_l2_bound":grad/ridge,
                        "calibration_address_nll":nll,"fit_objective":objective,
                        "LBFGS_iterations":int(opt.state[z]["n_iter"])})
    winner = min(range(len(entries)),key=lambda i:(entries[i]["calibration_address_nll"],-entries[i]["ridge"]))
    if not all(item["gradient_l2"]<=GRAD_NORM_MAX and item["LBFGS_iterations"]<=250 for item in entries):
        raise ProbeConvergenceError(entries)
    return Readout(values[winner],entries[winner]["ridge"],tuple(entries))


def features_for(kind,layers,role,components,ordinals):
    require(kind in KINDS and len(layers)==2, "E377_unregistered_address_readout_class")
    q,k = layers[0 if kind=="first_block" else 1]
    require(q.shape[:-1]==(len(components),*LAYOUT), "E377_context_readout_group_shape")
    if kind=="key_mismatch":
        k = k[derangement(role,components,ordinals)]
    return design(q,k,kind=="query_only")


def exact_collision_ceiling(q,k,target):
    check_operands(q,k)
    require(target.shape==q.shape[:-1], "E377_collision_cardinality")
    rows = {}
    for a,b,t in zip(q.reshape(-1,8),k.reshape(-1,6,8),target.ravel(),strict=True):
        key = a.tobytes()+b.tobytes()
        counts = rows.setdefault(key,[0]*6)
        require(0<=t<6, "E377_collision_invalid_label")
        counts[t]+=1
    return {"rows":int(target.size),"distinct_feature_classes":len(rows),
            "mixed_label_feature_classes":sum(sum(x>0 for x in counts)>1 for counts in rows.values()),
            "strict_row_empirical_deterministic_max":float(sum(max(v) for v in rows.values())/target.size)}


def summarize_rank(scores,classes):
    choice,_ = choose(scores)
    match = choice==classes
    return {"rows":int(match.size),"base_contexts":len(match),"strict_top1":float(match.mean()),
            "strict_complete_16":float(match.reshape(len(match),-1).all(axis=-1).mean()),
            "strict_abstention":float((choice==-1).mean()),"address_nll":float(nll_numpy(scores,classes).mean())}


def fixture():
    torch.set_num_threads(1)
    gen=np.random.Generator(np.random.PCG64(377481))
    x=gen.normal(size=(96,8))
    # Native dot doesn't decode the deliberately negated score. The learned
    # convex readout sees only the unchanged eight-dimensional inputs.
    k=gen.normal(size=(96,6,8))
    y=(-raw_dot(x,k)).argmax(axis=-1)
    result=fit_readout(design(x[:64],k[:64]),y[:64],design(x[64:],k[64:]),y[64:])
    score=result.predict(design(x[64:],k[64:]))
    trained_fraction=float((choose(score)[0]==y[64:]).mean())
    require(trained_fraction>=.60 and not np.any(choose(raw_dot(x[64:],k[64:]))[0]==y[64:]),
            "E377_probe_fixture_failed_readable_inversion")
    zeros=np.zeros((2,6),dtype=np.float64)
    eps=zeros.copy()
    eps[0,0],eps[1,0]=STRICT_MARGIN,np.nextafter(STRICT_MARGIN,np.inf)
    require(hard_positions(zeros).tolist()==[-1,-1] and hard_positions(eps).tolist()==[-1,BITS[0]],
            "E377_strict_tie_or_threshold_boundary")
    cap=exact_collision_ceiling(np.zeros((4,8)),np.zeros((4,6,8)),np.array([0,0,0,1]))
    require(cap=={"rows":4,"distinct_feature_classes":1,"mixed_label_feature_classes":1,
                  "strict_row_empirical_deterministic_max":.75}, "E377_collision_fixture")
    require(np.all(derangement("fixture",np.array([2,2,4,4]),np.array([0,1,0,1]))!=np.arange(4)),
            "E377_mismatch_fixture_fixed_point")
    return {"deterministic_binary64_ridge_grid_and_gradient_gate":True,
            "synthetic_inverse_address_top1":trained_fraction,"synthetic_dot_top1":0.0,
            "ties_and_exact_strict_boundary_abstain":True,"same_layout_whole_context_key_derangement":True,
            "exact_feature_collision_cap":cap}


def resource_fixture():
    """Full declared design sizes on generated numerical operands only."""
    from time import monotonic

    gen=np.random.Generator(np.random.PCG64(377491))
    layers={}
    groups={}
    labels={}
    for role,n in (("probe_fit",360),("calibration",144)):
        layers[role]=tuple((gen.standard_normal((n,*LAYOUT,8)),
                            gen.standard_normal((n,*LAYOUT,6,8))) for _ in range(2))
        groups[role]=np.repeat(np.arange(n//12),12),np.tile(np.arange(12),n//12)
        labels[role]=(-raw_dot(*layers[role][1])).argmax(axis=-1)
    durations={}
    for kind in KINDS:
        start=monotonic()
        a,b=(features_for(kind,layers[r],r,*groups[r]) for r in ("probe_fit","calibration"))
        decoder=fit_readout(a,labels["probe_fit"],b,labels["calibration"])
        require(np.isfinite(decoder.coefficients).all(),"E377_resource_fixture_nonfinite")
        durations[kind]=monotonic()-start
    return {"per_class_wall_s":durations,"all_four_designs_wall_s":sum(durations.values()),
            "synthetic_fit_rows":5760,"synthetic_calibration_rows":2304,"generated_no_checkpoint":True}
