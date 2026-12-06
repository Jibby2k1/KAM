"""Matched lexical-anchored heads before and after pooling successor tokens."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


G = .03324692364810315
ETA = .316037864240066
MODES = ("record", "group")
OBJECTIVES = ("ordinary", "token", "representative")
FEATURES = ("depth", "recency", "local_log_odds", "prefix_frequency",
            "depth_x_recency", "depth_x_local")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True, indent=2)+"\n")


def checked(path, digest):
    assert sha(path)==digest, path
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def bank_weights(bank):
    depth=bank[...,3]
    log_age=np.log1p(bank[...,2]/8.)
    lex=np.where(depth>0,.75*depth-.40*log_age,-1e4)
    unnorm=np.exp(lex-lex.max(1,keepdims=True))*(depth>0)
    return unnorm/np.maximum(unnorm.sum(1,keepdims=True),1.)


def equal_groups(labels, valid):
    return (labels[:,:,None]==labels[:,None,:]) & valid[:,:,None] & valid[:,None,:]


def prefix_features(tape, capture):
    x=tape["x"]
    prev,cur=tape["bank"].transpose(1,0,2,3)
    target=cur[...,0]
    base=bank_weights(cur)
    depth=cur[...,3]/4.
    recent=1-np.log1p(cur[...,2]/8.)/np.log(257.)
    local=np.clip((capture["record_logp"]-capture["peak_logp"][:,None])/16.,-2.,0.).astype(float)
    frequency=np.log1p((x[:,None,:]==target[:,:,None]).sum(2))/np.log(129.)
    features=np.stack((depth,recent,local,frequency,depth*recent,depth*local),axis=2)
    valid=cur[...,3]>0
    partition=equal_groups(target,valid)
    group_mass=np.einsum("bij,bj->bi",partition,base)
    pooled=np.einsum("bij,bjd->bid",partition,base[:,:,None]*features)
    pooled=np.divide(pooled,group_mass[:,:,None],out=np.zeros_like(pooled),where=group_mass[:,:,None]>0.)
    old=bank_weights(prev[:,:12])
    compatibility=old*(prev[:,:12,0]==x[:,-1,None])
    evidence=compatibility.sum(1)
    old_active=(prev[:,:12,3]>0).any(1)
    observed_prob=np.exp(capture["observed_logp"].astype(float))
    denom=(1-G*old_active)*observed_prob+G*evidence
    retained_gate=ETA*G*evidence/denom
    conditional=np.divide(compatibility,evidence[:,None],out=np.zeros_like(compatibility),
                          where=evidence[:,None]>0.)
    return features,pooled,base,retained_gate,conditional


def load(work, backbone, name, expected, role):
    receipt=read(work/f"receipt-{backbone}-{name}.json")
    assert receipt["lock"]==sha(work/"CAPTURE_LOCK.json") and receipt["tape"]==expected
    tape=checked(work/f"tape-{name}.npz", expected)
    prefix=checked(work/f"prefix-{backbone}-{name}.npz", receipt["prefix"])
    f,group,base,gate,conditional=prefix_features(tape,prefix)
    outcomes=checked(work/f"labels-{backbone}-{name}.npz", receipt["labels"])
    np.testing.assert_array_equal(outcomes["y"],tape["y"])
    y=outcomes["y"]
    target=tape["bank"][:,1,:,0]
    match=(target==y[:,None]) & (base>0.)
    previous=tape["bank"][:,0,:12,1]
    retained=(conditional*(previous==y[:,None])).sum(1)
    local=np.exp(outcomes["target_logp"].astype(float))
    coeff=(1-gate)*G
    common=(1-gate)*(1-G*(base.sum(1)>0))*local+gate*retained
    assert np.all(common>0.) and len(y)==receipt["targets"]
    return dict(record=f,group=group,w=base,hit=match,common=common,coeff=coeff,local=local,
                labels=target,truth=y,source=role,receipt=sha(work/f"receipt-{backbone}-{name}.json"))


def record_probs_np(feature, base, theta):
    z=np.einsum("bif,f->bi",feature,theta)
    z=np.where(base>0,z,-1e4)
    w=base*np.exp(z-z.max(1,keepdims=True))
    total=w.sum(1,keepdims=True)
    return w/np.where(total>0,total,1.)


def p_gold(data, mode, theta):
    w=record_probs_np(data[mode],data["w"],theta)
    return data["common"]+data["coeff"]*(w*data["hit"]).sum(1)


def train_loss(theta,data,choice,mode,objective):
    anchor=data["w"]
    log_anchor=torch.where(anchor>0,anchor.clamp_min(1e-30).log(),-10000.)
    prob=torch.softmax(log_anchor+data[mode]@theta,dim=1)*(anchor>0.)
    eligible=data["hit"].any(1)
    success=(prob*data["hit"]).sum(1)
    if objective=="ordinary":
        return -(data["common"]+data["coeff"]*success).log().mean()
    if objective=="representative":
        success=prob.gather(1,choice[:,None]).squeeze(1)
        if mode=="group":
            # Subtract the fixed within-group cross entropy so the expression
            # follows the identical numerical trajectory, not just in reals.
            # The omitted addend is verified with the literal loss in fixtures.
            success=(prob*data["hit"]).sum(1)
    return -(success.clamp_min(1e-30).log()*eligible).sum()/eligible.sum().clamp_min(1)
