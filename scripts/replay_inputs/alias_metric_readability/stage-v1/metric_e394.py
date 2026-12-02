"""Deterministic phase inverse, symmetric whitening and supervised alignment."""
import numpy as np

from probe_e377 import nll_numpy
from source_e377 import BITS, LAYOUT, require
from source_e394 import exact_groups

RIDGE=.01
RANKS=(2,4,8)
METHODS=("raw_cosine","inverse_cosine","white_distance","aligned","key_mismatch","position_only",
         "first_slot","recent_slot")
ALIGN=("aligned","key_mismatch","position_only")
HYBRID=("raw_cosine","inverse_cosine","white_distance","aligned","key_mismatch","first_block")
GROUP_SALT="kam-e394-key-derangement-v1"
ROLE_NAMES=("fit","calibration","literal","gloss")


def invert_rotation(state,c,s):
    require(state.dtype==np.float64 and c.dtype==s.dtype==np.float64
            and state.shape[-1]==2*c.shape[-1] and c.shape==s.shape
            and np.isfinite(state).all() and np.isfinite(c).all() and np.isfinite(s).all(),
            "E394_inverse_phase_geometry")
    d=c*c+s*s
    require(np.all(d>0),"E394_noninvertible_position_rotation")
    a,b=state[...,::2],state[...,1::2]
    x=(c*a+s*b)/d
    y=(c*b-s*a)/d
    return np.stack((x,y),axis=-1).reshape(state.shape)


def phase_buffers(model):
    layer=model.blocks[1].attn
    c,s=(x.detach().double().cpu().numpy().copy() for x in (layer.cosine,layer.sine))
    require(c.shape==s.shape==(80,4) and 47>max(BITS),"E394_frozen_native_phase_map")
    return c,s


def native_no_phase(layers,phases,layer=1):
    c,s=phases
    q,k=layers[layer]
    return (invert_rotation(q,c[47],s[47]),
            invert_rotation(k,c[np.asarray(BITS)],s[np.asarray(BITS)]))


def cosine(a,b):
    norm=np.sqrt(np.sum(a*a,axis=-1,keepdims=True)*np.sum(b*b,axis=-1))
    dot=np.einsum("...d,...jd->...j",a,b,optimize=False)
    return np.divide(dot,norm,out=np.zeros_like(dot),where=norm>0)


def whiten(x):
    d=x.shape[-1]
    a=x.reshape(-1,d)
    center=a.mean(axis=0,dtype=np.float64)
    z=a-center
    G=(z.T@z)/len(z)
    eigen,basis=np.linalg.eigh(G)
    transform=(basis*(eigen.clip(min=0)+RIDGE)**-.5)@basis.T
    return center,transform


def as_white(x,center,transform):
    return (x-center)@transform


def position_features(k):
    return np.broadcast_to(np.eye(8,dtype=np.float64)[:6],k.shape)


def contextual_mix(k,role):
    from hashlib import sha256
    require(role in ROLE_NAMES and len(k)>=2,"E394_source_role_derangement")
    g,o=exact_groups(len(k))
    order=sorted(range(len(k)),key=lambda i:sha256(
        f"{GROUP_SALT}/{role}/{g[i]}/{o[i]}".encode("ascii")).digest())
    donors=np.empty(len(k),dtype=np.int64)
    for i,j in zip(order,(*order[1:],order[0]),strict=True):
        donors[i]=j
    require(len(np.unique(donors))==len(k) and np.all(donors!=np.arange(len(k))),
            "E394_mismatch_preserves_group_axis_as_exact_derangement")
    return k[donors]


def inputs(kind,q,k,role):
    require(kind in ALIGN and q.shape==(*k.shape[:-2],8) and k.shape[-2:]==(6,8),
            "E394_compact_address_feature_budget")
    if kind=="position_only":
        return q,position_features(k)
    return q,contextual_mix(k,role) if kind=="key_mismatch" else k


def aligned(a,b,state,rank):
    q=as_white(a,state["q_mean"],state["q_transform"])
    k=as_white(b,state["k_mean"],state["k_transform"])
    return cosine(q@state["U"][:,:rank],k@state["V"][:,:rank])


def fit_one(q,k,target,cq,ck,cal_target):
    q_mean,q_transform=whiten(q)
    k_mean,k_transform=whiten(k)
    Q=as_white(q,q_mean,q_transform)
    K=as_white(k,k_mean,k_transform)
    good=np.take_along_axis(K,target[...,None,None],axis=-2).squeeze(-2)
    margin=(6*good-K.sum(axis=-2))/5.
    S=(Q.reshape(-1,8).T@margin.reshape(-1,8))/target.size
    U,sv,Vh=np.linalg.svd(S,full_matrices=True)
    state={"q_mean":q_mean,"q_transform":q_transform,"k_mean":k_mean,"k_transform":k_transform,
           "U":U,"V":Vh.T,"singular":sv}
    values=[float(nll_numpy(aligned(cq,ck,state,r),cal_target).mean()) for r in RANKS]
    pick=min(range(len(RANKS)),key=lambda i:(values[i],RANKS[i]))
    summary={"rank":RANKS[pick],"rank_grid":list(RANKS),"calibration_nll":values,
             "signed_fit_covariance_singular_values":sv.tolist()}
    return state,summary


def fit_states(roles,labels):
    fit=roles["fit"]
    cal=roles["calibration"]
    states={}
    note={}
    for name in ALIGN:
        state,s=fit_one(*inputs(name,*fit,"fit"),labels["fit"],*inputs(name,*cal,"calibration"),
                        labels["calibration"])
        states[name]=state
        note[name]=s
    return states,note


def raw_equal(x,y):
    return x.shape==y.shape and x.dtype==y.dtype==np.float64 and np.array_equal(x.view(np.uint64),y.view(np.uint64))


def validate_operands(layers):
    (q0,k0),(q,k)=layers
    n=len(q)
    require(q.shape==(n,*LAYOUT,8) and k.shape==(n,*LAYOUT,6,8)
            and all(np.isfinite(x).all() for pair in layers for x in pair)
            and raw_equal(k[:,0],k[:,1]) and raw_equal(k0[:,0],k0[:,1])
            and raw_equal(q0[:,:,0],q0[:,:,1]) and raw_equal(k0[:,:,0],k0[:,:,1]),
            "E394_initial_exact_causal_operands")


def score_role(layers,phase,states,selections,role):
    validate_operands(layers)
    q,k=native_no_phase(layers,phase)
    stockq,stockk=layers[1]
    z=states["aligned"]
    def white_distance(a,b):
        xx=as_white(a,z["q_mean"],z["q_transform"])
        yy=as_white(b,z["k_mean"],z["k_transform"])
        return -np.square(xx[...,None,:]-yy).mean(axis=-1)
    actual_score=lambda a,b:aligned(a,b,z,selections["aligned"]["rank"])
    mismatch_score=lambda a,b:aligned(a,b,states["key_mismatch"],selections["key_mismatch"]["rank"])
    qq,kk=inputs("key_mismatch",q,k,role)
    out={"raw_cosine":cosine(stockq,stockk),"inverse_cosine":cosine(q,k),
         "white_distance":white_distance(q,k),"aligned":actual_score(q,k),
         "key_mismatch":mismatch_score(qq,kk),
         "position_only":aligned(*inputs("position_only",q,k,role),states["position_only"],selections["position_only"]["rank"]),
         "first_slot":np.broadcast_to(np.eye(6)[0],(*q.shape[:-1],6)),
         "recent_slot":np.broadcast_to(np.eye(6)[5],(*q.shape[:-1],6))}
    result={f"rank/{key}":score for key,score in out.items()}
    if role!="literal":
        return result
    mapping={"raw_cosine":(stockq,stockk,cosine),"inverse_cosine":(q,k,cosine),
             "white_distance":(q,k,white_distance),"aligned":(q,k,actual_score),
             "key_mismatch":(qq,kk,mismatch_score),"first_block":(*layers[0],cosine)}
    for name,(a,b,call) in mapping.items():
        result[f"key_anchor/{name}"]=np.stack(
            [call(np.broadcast_to(a[:,:,i:i+1],a.shape),b) for i in range(2)],axis=1)
        result[f"query_anchor/{name}"]=np.stack(
            [call(a,np.broadcast_to(b[:,i:i+1],b.shape)) for i in range(2)],axis=1)
    return result
