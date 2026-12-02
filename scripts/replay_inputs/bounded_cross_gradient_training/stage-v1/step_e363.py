"""Norm-matched intervention on the off-diagonal auxiliary normalization VJP."""
from dataclasses import dataclass
from math import isfinite

import torch

from bounded_cross_e360 import strength


ARMS = ('native_teacher', 'decreased_cross_gradient', 'increased_cross_gradient')
ACTIVE = 'active'


def need(ok, error):
    if not ok:
        raise ValueError(error)


def exact(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and torch.equal(
        left.detach().contiguous().reshape(-1).view(torch.uint8),
        right.detach().contiguous().reshape(-1).view(torch.uint8))


def vector(output, params, grad_output=None):
    grad = torch.autograd.grad(output, params, grad_outputs=grad_output, retain_graph=True,
                               create_graph=False, allow_unused=True, materialize_grads=False)
    return torch.cat([torch.zeros_like(p,dtype=torch.float64).reshape(-1) if v is None
                      else v.detach().double().reshape(-1) for p,v in zip(params,grad,strict=True)])


def raw_vjps(raw, feature, teacher):
    square=(feature-teacher).square()
    native=square.sum(-1).mean()
    first=square[...,:2].sum(-1).mean()
    second=square[...,2:].sum(-1).mean()
    derivatives=[]
    for loss in (native,first,second):
        value,=torch.autograd.grad(loss,(raw,),retain_graph=True,create_graph=False)
        derivatives.append(value.detach())
    direct,one,two=derivatives
    cross=torch.cat((two[...,:2],one[...,2:]),dim=-1)
    return native,direct,cross,(one,two)


def surrogate(reference, raw, output_vjp):
    return reference.detach() + ((raw-raw.detach())*output_vjp).sum()


def same_persistent_gradient(parameters, recorded):
    return all(p._version==version and (p.grad is None if before is None else
               p.grad is not None and exact(p.grad,before)) for p,(version,before) in
               zip(parameters,recorded,strict=True))


@dataclass(frozen=True)
class Update:
    loss: torch.Tensor
    scalar: torch.Tensor
    auxiliary: torch.Tensor
    raw: torch.Tensor
    feature: torch.Tensor
    predicted: torch.Tensor
    reason: str
    reference_norm: float
    actual_norm: float
    candidate_norms: tuple
    cross_output_gradient_norm: float
    parameter_separation_ratio: float
    strength: float
    cross_pullback_norm: float


def prepare(model,x,y,target,adaptive,arm,policy,*,audit_prior=False):
    need(arm in ARMS and x.shape[:-1]==y.shape==target.shape[:-1] and target.shape[-1]==4,
         'unexpected_registered_E363_model_or_input')
    raw=model.encoder(x.flatten(0,1))[:,-1].reshape(*x.shape[:-1],4)
    feature=adaptive.normalize(raw)*(x[...,4:8]!=6).any(-1,keepdim=True)
    predicted,info=adaptive.batch_solve(feature,y,model.prior,adaptive.RIDGE)
    need(predicted.dtype==feature.dtype==target.dtype==torch.float32 and not bool(info.ne(0).any()) and
         bool(torch.isfinite(raw).all()),'nonfinite_or_inconsistent_inherited_E363_predictor')
    scalar=(predicted-y).square().mean()
    params=tuple(p for p in model.encoder.parameters() if p.requires_grad)
    need(bool(params) and all(p is not model.prior for p in params),'no_shared_encoder_or_prior_binding')
    tracked=params+(model.prior,)
    snapshots=tuple((p._version,p.grad.detach().clone() if p.grad is not None else None) for p in tracked) if audit_prior else None
    native,direction,cross,_decomposed=raw_vjps(raw,feature,target)
    native_grad=vector(native,params)
    reference=float(native_grad.norm())
    pullback=vector(raw,params,direction)
    discrepancy=float((native_grad-pullback).norm())
    need(isfinite(reference) and discrepancy<=1e-12+2e-5*reference,'native_auxiliary_raw_pullback_changed')
    cross_grad=vector(raw,params,cross)
    cross_grad_norm=float(cross_grad.norm())
    amount=strength(reference,cross_grad_norm)
    edit=amount*cross
    initial=(direction-edit,direction+edit)
    norms=tuple(float(vector(raw,params,v).norm()) for v in initial)
    cross_norm=float(cross.double().norm())
    need(isfinite(cross_norm) and all(isfinite(v) for v in norms),'nonfinite_off_diagonal_or_candidate_gradient')
    separation=0.
    status='small_or_cancelled_gradient'
    replacements=None
    scaled_norms=(reference,reference)
    if min((reference,*norms))>policy['min_norm']:
        scale=tuple(reference/n for n in norms)
        status='out_of_range_radial_scaling'
        if all(policy['min_global_scale']<=s<=policy['max_global_scale'] for s in scale):
            proxies=tuple(surrogate(native,raw,s*z) for s,z in zip(scale,initial,strict=True))
            need(all(exact(proposal,native) for proposal in proxies),'zero_forward_surrogate_changed_auxiliary_bits')
            realized=tuple(vector(loss,params) for loss in proxies)
            separation=float((realized[0]-realized[1]).norm())/reference
            status='insufficient_symmetric_separation'
            if separation>=policy['min_edit_delta_relative']:
                scaled_norms=tuple(float(v.norm()) for v in realized)
                status='actual_norm_mismatch'
                if all(abs(n-reference)<=policy['norm_abs_tolerance']+policy['norm_rtol']*reference
                       for n in scaled_norms):
                    replacements=proxies
                    status=ACTIVE
    applied,actual=native,reference
    if arm!=ARMS[0] and replacements is not None:
        lane=ARMS.index(arm)-1
        applied,actual=replacements[lane],scaled_norms[lane]
    if audit_prior:
        (probe,)=torch.autograd.grad(applied,(model.prior,),retain_graph=True,allow_unused=True,materialize_grads=False)
        need(probe is None and same_persistent_gradient(tracked,snapshots),'auxiliary_prior_or_persistent_gradient_changed')
    full=scalar+.25*applied
    need(exact(full,scalar+.25*native),'same_state_full_objective_value_changed')
    return Update(full,scalar,native,raw,feature,predicted,status,reference,actual,norms,cross_norm,separation,amount,cross_grad_norm)


def train_step(model,optimizer,minibatch,adaptive,arm,policy,*,audit_prior=False):
    optimizer.zero_grad(set_to_none=True)
    observed=prepare(model,*minibatch,adaptive,arm,policy,audit_prior=audit_prior)
    observed.loss.backward()
    optimizer.step()
    return observed
