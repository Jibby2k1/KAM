"""Fixed-state decomposition and shared scaling of normalization cotangents."""
from dataclasses import dataclass
from math import isfinite
from typing import Callable

import torch


FLOOR=1e-6
ARMS=("native","full_decrease","tangent_decrease","radial_decrease","scale_only")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def split(z,c):
    reference=z.detach()
    cross=c.detach()
    valid=reference.norm(dim=-1,keepdim=True)>FLOOR
    v=reference.double()
    u=cross.double()
    square=v.square().sum(-1,keepdim=True)
    ratio=(u*v).sum(-1,keepdim=True)/torch.where(valid,square,torch.ones_like(square))
    radial=torch.where(valid,ratio*v,torch.zeros_like(v)).to(c.dtype)
    tangential=torch.where(valid,cross-radial,torch.zeros_like(cross))
    included=torch.where(valid,cross,torch.zeros_like(cross))
    scale=torch.maximum(v.norm(dim=-1)*u.norm(dim=-1),torch.full_like(v[...,0],1e-12))
    tangent_error=float(((v*tangential.double()).sum(-1).abs()/scale).max())
    size=torch.maximum(u.norm(dim=-1),torch.full_like(u[...,0],1e-12))
    sum_error=float(((radial.double()+tangential.double()-included.double()).norm(dim=-1)/size).max())
    return included,tangential,radial,{
        "strictly_above_floor_rows":int(valid.sum()),"clamped_or_boundary_rows":valid.numel()-int(valid.sum()),
        "nonzero_cross_in_unedited_floor_rows":int(((~valid)&cross.ne(0).any(-1,keepdim=True)).sum()),
        "relative_tangency_error":tangent_error,"relative_recombination_error":sum_error,
    }


@dataclass(frozen=True)
class Edit:
    raw_by_arm: dict
    strength: float
    scale: float
    stock_norm: float
    cross_norms: tuple
    updated_norms: dict
    original_E363_strength: float
    edit_active: bool
    component_audit: dict


def compose(z,d,c,native_norm,pullback: Callable,min_norm=1e-12):
    combined,tangent,radial,check=split(z,c)
    need(max(check["relative_tangency_error"],check["relative_recombination_error"])<=5e-5,
         "raw_split_geometry_outside_registered_budget")
    norms=tuple(float(pullback(g).norm()) for g in (combined,tangent,radial))
    need(isfinite(native_norm) and all(isfinite(n) and n>=0 for n in norms),"nonfinite_split_parameter_gradient")
    check.update({name:float(g.double().norm()) for name,g in
                  (("raw_stock_norm",d),("raw_cross_norm",combined),("raw_radial_norm",radial),
                   ("raw_tangent_norm",tangent))})
    maximum=max(norms)
    if min(native_norm,maximum)<=min_norm:
        return Edit({name:d for name in ARMS},0.,1.,native_norm,norms,
                    {name:native_norm for name in ARMS},0.,False,check)
    old_max=norms[0]
    old_strength=min(1.,native_norm/(2*old_max)) if old_max>min_norm else 1.
    strength=min(1.,native_norm/(2*maximum))
    full=d-strength*combined
    old_norm=float(pullback(full).norm())
    need(isfinite(old_norm) and old_norm>min_norm,"degenerate_full_raw_gradient")
    scale=native_norm/old_norm
    need(.25<=scale<=4.,"shared_full_radial_scale_out_of_bounds")
    arms={"native":d,"full_decrease":scale*full,"tangent_decrease":scale*(d-strength*tangent),
          "radial_decrease":scale*(d-strength*radial),"scale_only":scale*d}
    updated={name:(native_norm if name=="native" else float(pullback(g).norm())) for name,g in arms.items()}
    need(all(isfinite(n) and n>=0 for n in updated.values()) and
         abs(updated["full_decrease"]-native_norm)<=1e-12+2e-5*native_norm,
         "actual_full_encoder_norm_differs_from_native")
    edit=float(pullback(arms["full_decrease"]-d).norm())>0.02*native_norm
    return Edit(arms,strength,scale,native_norm,norms,updated,old_strength,edit,check)


def read_motion(raw0,feature0,pred0,raw1,feature1,pred1,target):
    change=raw1.double()-raw0.double()
    _,tangent,radial,metrics=split(raw0,change)
    error0=(pred0.double()-target.double()).square().mean()
    error1=(pred1.double()-target.double()).square().mean()
    variance=target.double().square().mean()
    need(float(variance)>0,"readback_target_null_error_zero")
    stats={"raw_radial_mse":float(radial.square().mean()),"raw_tangent_mse":float(tangent.square().mean()),
           "raw_mean_radius_change":float((raw1.double().norm(dim=-1)-raw0.double().norm(dim=-1)).mean()),
           "normalized_feature_mse_change":float((feature1.double()-feature0.double()).square().mean()),
           "causal_nmse_before":float(error0/variance),"causal_nmse_after":float(error1/variance),
           "causal_nmse_delta":float((error1-error0)/variance)}
    need(all(isfinite(x) for x in stats.values()),"nonfinite_generated_readback")
    return stats
