"""Portable paired binary64 ranking models with development-only selection."""
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from design import FACTOR_SCALE, FEATURE_SCALE, STRICT_THRESHOLD, pin, require

RIDGE=(1e-4,1e-3,1e-2)
METHODS=("factorized","full","svd_rank3","key_only","raw_dot","query_only","fixed_slot","teacher_oracle")
LEARNED=METHODS[:4]
FIT_GRAD=1e-6
MARGIN_BINS=(0.,.10,.30,.70,np.inf)


def numpy(tensor):
    return tensor.detach().to("cpu").contiguous().numpy().copy()


def design_float(panel,kind):
    if kind=="key_only":
        return (panel.left-panel.right).astype(np.float64)/FEATURE_SCALE
    return panel.feature_matrix().astype(np.float64)/FEATURE_SCALE**2


def ranking_loss(margins,signed):
    return float(np.logaddexp(0,-signed*margins).mean())


def convex_path(train_x,train_y,device):
    """Optimize restricted full-grid convex raw ridge under an invertible preconditioner."""
    t=torch.as_tensor(train_x,device=device,dtype=torch.float64)
    y=torch.as_tensor(train_y,device=device,dtype=torch.float64)
    n,d=t.shape
    with torch.no_grad():
        gram=.25*(t.T@t)/n
        e,v=torch.linalg.eigh(gram)
    output=[]
    for ridge in RIDGE:
        start=perf_counter()
        transform=(v*(e.clamp_min(0)+ridge).rsqrt())@v.T
        whiten=t@transform
        coef=torch.zeros(d,device=device,dtype=torch.float64,requires_grad=True)
        opt=torch.optim.LBFGS([coef],lr=1.,max_iter=120,max_eval=240,tolerance_grad=1e-10,
                              tolerance_change=1e-16,history_size=20,line_search_fn="strong_wolfe")
        def evaluate():
            opt.zero_grad(set_to_none=True)
            value=(F.softplus(-y*(whiten@coef))).mean()+.5*ridge*(transform@coef).square().sum()
            value.backward()
            return value
        opt.step(evaluate)
        w=(transform@coef.detach()).requires_grad_(True)
        objective=F.softplus(-y*(t@w)).mean()+.5*ridge*w.square().sum()
        raw_grad=float(torch.autograd.grad(objective,w)[0].norm())
        result=numpy(w)
        require(np.isfinite(result).all() and raw_grad<=FIT_GRAD
                and opt.state[coef]["n_iter"]<=120,"registered full-ridge optimizer gate failed")
        output.append((result,{"lambda":ridge,"gradient_l2":raw_grad,
                              "loss":float(objective.detach()),"coefficient_l2":float(np.linalg.norm(result)),
                              "iterations":int(opt.state[coef]["n_iter"]),
                              "wall_s":perf_counter()-start}))
    return output


def factor_path(train_x,train_y,device,spec,seed):
    """No early stopping. Reload identical initial factors for all matched arms."""
    x=torch.as_tensor(train_x,device=device,dtype=torch.float64)
    y=torch.as_tensor(train_y,device=device,dtype=torch.float64)
    gen=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,603199,spec.dims,spec.rank])))
    initial=tuple(gen.normal(0,.1,size=(spec.dims,spec.rank)) for _ in range(2))
    stages=[]
    for ridge in RIDGE:
        t0=perf_counter()
        a,b=[torch.tensor(t,device=device,dtype=torch.float64,requires_grad=True) for t in initial]
        opt=torch.optim.Adam((a,b),lr=.04,foreach=False,fused=False)
        def loss():
            w=(a@b.T).flatten()
            return F.softplus(-y*(x@w)).mean()+.5*ridge*(a.square().sum()+b.square().sum())
        for _ in range(spec.adam_steps):
            opt.zero_grad(set_to_none=True)
            value=loss()
            value.backward()
            opt.step()
        value=loss()
        da,db=torch.autograd.grad(value,(a,b))
        raw_grad=float(torch.sqrt(da.square().sum()+db.square().sum()))
        result=numpy((a@b.T).flatten())
        require(np.isfinite(result).all() and np.isfinite([raw_grad,float(value.detach())]).all(),
                "nonfinite fixed factorized outcome")
        stages.append((result,{"lambda":ridge,"gradient_l2":raw_grad,
                              "loss":float(value.detach()),"coefficient_l2":float(np.linalg.norm(result)),
                              "iterations":spec.adam_steps,"wall_s":perf_counter()-t0,
                              "common_initializer_sha256":[pin(v) for v in initial]}))
    return stages


def rank_project(path,spec):
    projections=[]
    for matrix,receipt in path:
        t0=perf_counter()
        U,values,Vh=np.linalg.svd(matrix.reshape(spec.dims,spec.dims),full_matrices=False)
        output=((U[:,:spec.rank]*values[:spec.rank])@Vh[:spec.rank]).ravel()
        projections.append((output,{"lambda":receipt["lambda"],"rank":spec.rank,
                                    "fitting_reused_full_ridge_grid":True,"wall_s":perf_counter()-t0,
                                    "original_singular_values":values.tolist()}))
    return projections


def select(path,dev_x,y,fit_x,fit_y):
    rows=[]
    for w,r in path:
        fit=fit_x@w
        d=dev_x@w
        rows.append({**r,"rank_model_state_sha256":pin(w),
            "fit_pair_nll":ranking_loss(fit,fit_y),"calibration_pair_nll":ranking_loss(d,y),
            "fit_pair_strict_accuracy":float((fit_y*fit>STRICT_THRESHOLD).mean())})
    i=min(range(len(rows)),key=lambda i:(rows[i]["calibration_pair_nll"],-rows[i]["lambda"]))
    return path[i][0],{"selected_lambda":rows[i]["lambda"],"fixed_grid":rows}


def fit_condition(panel,validation,gauge,seed,spec,device):
    y=np.sign(panel.targets(gauge))
    z=np.sign(validation.targets(gauge))
    X=design_float(panel,"full")
    A=design_float(validation,"full")
    K=design_float(panel,"key_only")
    KA=design_float(validation,"key_only")
    full=convex_path(X,y,device)
    paths={"factorized":factor_path(X,y,device,spec,seed),"full":full,
           "svd_rank3":rank_project(full,spec),"key_only":convex_path(K,y,device)}
    out={}
    summary={}
    for arm in LEARNED:
        select_geometry=(KA,K) if arm=="key_only" else (A,X)
        out[arm],summary[arm]=select(paths[arm],select_geometry[0],z,select_geometry[1],y)
    return out,summary


def zero_tie_margin(n):
    return np.zeros((n,2),dtype=np.float64)


def mirrored(base):
    return np.stack((base,-base),axis=-1)


def predict(panel,states,gauge):
    targets=panel.scalar_margin(gauge)
    linear={name:mirrored(design_float(panel,name)@states[name]) for name in LEARNED}
    raw=((panel.query*(panel.left-panel.right)).sum(axis=-1)).astype(np.float64)/FEATURE_SCALE**2
    return {**linear,"raw_dot":mirrored(raw),"query_only":zero_tie_margin(panel.size),
            "fixed_slot":np.ones((panel.size,2),dtype=np.float64),"teacher_oracle":mirrored(targets)}


def score(panel,margins,gauge):
    correct=panel.scalar_margin(gauge)
    oriented=mirrored(np.sign(correct))
    require(margins.shape==oriented.shape and np.isfinite(margins).all(),"missing strict paired ranking scores")
    gain=oriented*margins
    accept=gain>STRICT_THRESHOLD
    both=accept.all(axis=-1)
    exact=(np.abs(margins)<=STRICT_THRESHOLD)
    query_success=both.reshape(len(np.unique(panel.group)),-1).all(axis=-1)
    margin_bins=[]
    abs_truth=np.abs(correct)
    for a,b in zip(MARGIN_BINS,MARGIN_BINS[1:]):
        m=(abs_truth>=a)&(abs_truth<b)
        margin_bins.append({"range":[a,None if np.isinf(b) else b],"candidate_pairs":int(m.sum()),
                     "strict_mirrored_pair_accuracy":float(both[m].mean()) if m.any() else None,
                     "signed_mean_score":float(gain[m].mean()) if m.any() else None})
    return {"mirrored_rows":oriented.size,"candidate_pairs":panel.size,"query_groups":len(query_success),
            "individual_strict_accuracy":float(accept.mean()),"strict_both_orders_accuracy":float(both.mean()),
            "strict_all_candidate_pairs_per_query":float(query_success.mean()),
            "strict_tie_rate":float(exact.mean()),"NLL":float(np.logaddexp(0,-gain).mean()),
            "signed_mean_score":float(gain.mean()),"teacher_margin_bins":margin_bins,
            "sample_pair_per_query":both.reshape(len(query_success),-1).mean(axis=-1)}
