"""Symmetric FP32 state plan, BF16 cast telemetry, and fixed-coordinate hook."""
from dataclasses import dataclass

from common import require
from geometry import raw_equal


GRID = ("aa","ab","ba","bb")
BOUNDARIES = ("layer_07.ingress","final_norm_input")
SIGNS = (1,-1,-1,1)


def coefficients(x):
    """x is a four-cell tensor with hidden features along its final dimension."""
    aa,ab,ba,bb = x.unbind(0)
    return (((aa+bb)+(ab+ba))/4, ((ba+bb)-(aa+ab))/4,
            ((ab+bb)-(aa+ba))/4, ((aa+bb)-(ab+ba))/4)


def rotate(torch,delta):
    require(delta.shape[-1] > 0 and delta.shape[-1]%2 == 0, "rotation needs complete adjacent channel pairs")
    pairs=delta.reshape(*delta.shape[:-1],-1,2)
    return torch.stack((-pairs[...,1],pairs[...,0]),dim=-1).reshape_as(delta)


def rms(x):
    return float(x.double().square().mean().sqrt())


def span_max(x):
    return float(x.abs().max())


@dataclass
class Contrasts:
    projected: dict
    rotated: dict
    telemetry: dict


def plan_edits(torch,grid,limits):
    require(set(grid)==set(GRID) and all(x.dtype==torch.bfloat16 and x.ndim==2
            and x.shape==grid["aa"].shape and x.device==grid["aa"].device for x in grid.values()),
            "bf16 factorial trace must retain four aligned target-state arrays")
    data=torch.stack([grid[g] for g in GRID]).float()
    require(data.shape[1]>0 and bool(torch.isfinite(data).all()), "empty or nonfinite state trace")
    anchor,main_a,main_b,delta=coefficients(data)
    r=rotate(torch,delta)
    signs=torch.tensor(SIGNS,device=data.device,dtype=data.dtype)[:,None,None]
    p=torch.where(delta==0,data,data-signs*delta)
    s=torch.where(r==0,data,data-signs*r)
    check_p=coefficients(p)
    check_s=coefficients(s)
    scale=max(1.,span_max(data),span_max(p),span_max(s))
    floor=limits["arithmetic_scaled_atol"]*scale
    plan_error=max(span_max(w-v) for x in (check_p,check_s) for w,v in zip(x[:3],(anchor,main_a,main_b),strict=True))
    intended=rms(delta)
    rotate_rms=rms(r)
    delta_r=delta.reshape(delta.shape[0],-1,2).double()
    rotate_pair=r.reshape(r.shape[0],-1,2).double()
    rotate_dot=span_max((delta_r*rotate_pair).sum(-1))
    require(plan_error<=floor and span_max(check_p[3])<=floor and
            span_max(check_s[3]-(delta-r))<=floor and rotate_dot<=floor
            and abs(intended-rotate_rms)<=limits["rotation_relative_atol"]*max(1e-12,intended),
            "planned marginal projection, rotation orthogonality or intended displacement changed")
    c_p=p.to(torch.bfloat16)
    c_s=s.to(torch.bfloat16)
    actual_p=c_p.float()
    actual_s=c_s.float()
    result_p=coefficients(actual_p)
    result_s=coefficients(actual_s)
    error_p=actual_p-p
    error_s=actual_s-s
    bound=error_p.abs().mean(0)
    # E052 applies when the planned interaction is zero; include actual FP32
    # planning cancellation error explicitly rather than attributing it to cast.
    bound_gap=max(0.,float((result_p[3].abs()-bound-check_p[3].abs()).max()))
    require(bound_gap<=floor and bool(torch.isfinite(actual_p).all() & torch.isfinite(actual_s).all()),
            "pointwise rounding bound or finite BF16 output missed")
    pr=rms(result_p[3])
    sr=rms(result_s[3])
    dp=rms(actual_p-data)
    ds=rms(actual_s-data)
    marg_p=[rms(a-b) for a,b in zip(result_p[:3],(anchor,main_a,main_b),strict=True)]
    marg_s=[rms(a-b) for a,b in zip(result_s[:3],(anchor,main_a,main_b),strict=True)]
    live=intended>limits["minimum_live_interaction_rms"]
    original=torch.stack([grid[g] for g in GRID])
    zeros_exact=(intended==0 and raw_equal(torch,c_p,original) and raw_equal(torch,c_s,original))
    ratio=pr/intended if intended else None
    mismatch=abs(dp-ds)/intended if intended else None
    movement=max(abs(dp-intended),abs(ds-intended))/intended if intended else None
    perturbation=max(*marg_p,*marg_s)/intended if intended else None
    measured={"live":live, "suppression":live and ratio<=limits["max_projected_fraction"],
              "realized_displacement":live and movement<=limits["max_displacement_drift_ratio"],
              "matched_realized_displacement":live and mismatch<=limits["max_displacement_mismatch_ratio"],
              "marginal_preservation":live and perturbation<=limits["max_marginal_and_anchor_drift_ratio"]}
    raw_position=delta.double().square().mean(-1).sqrt()
    projected_position=result_p[3].double().square().mean(-1).sqrt()
    measured_live=raw_position>limits["minimum_live_interaction_rms"]
    rows={"positions":data.shape[1], "hidden_width":data.shape[2],"raw_interaction_coefficient_rms":intended,
          "projected_interaction_coefficient_rms":pr,"rotated_interaction_coefficient_rms":sr,
          "planned_rotated_interaction_coefficient_rms":rms(check_s[3]),
          "intended_edit_rms":intended,"rotated_intended_edit_rms":rotate_rms,
          "rotation_pair_max_abs_inner_product":rotate_dot,"projected_residual_relative_to_raw":ratio,
          "projected_realized_displacement":dp,"rotated_realized_displacement":ds,
          "relative_projection_and_sham_displacement_mismatch":mismatch,
          "largest_relative_displacement_drift_from_intended":movement,
          "projected_intercept_first_second_rms_drift":marg_p,"rotated_intercept_first_second_rms_drift":marg_s,
          "projected_bf16_cast_rms":rms(error_p),"projected_bf16_cast_max_abs":span_max(error_p),
          "rotated_bf16_cast_rms":rms(error_s),"rotated_bf16_cast_max_abs":span_max(error_s),
          "pointwise_rounding_bound_max_abs_excess":bound_gap,"planned_marginal_max_abs_error":plan_error,
          "planned_effect_tolerance":floor,"live_coordinate_count":int(measured_live.sum()),
          "live_coordinates_meeting_projected_ratio":int((measured_live & (
               projected_position<=raw_position*limits["max_projected_fraction"])).sum()),
          "live_numeric_checks":measured, "live_numerical_gate_passed":all(measured.values()),
          "zero_interaction_grid_is_exact_noop":bool(zeros_exact)}
    return Contrasts(dict(zip(GRID,c_p.unbind(0),strict=True)),dict(zip(GRID,c_s.unbind(0),strict=True)),rows)


def boundary_module(dec,name):
    core=dec.model.model
    if name==BOUNDARIES[0]:
        return core.layers[7]
    require(name==BOUNDARIES[1], "unknown fixed coordinate boundary")
    return core.norm


class FixedPredecessorEdit:
    """Select all row-and-position pairs at one frozen hook, exactly once per forward."""
    def __init__(self,dec,boundary,batch,replace_values=None,expected=None):
        self.dec=dec
        self.module=boundary_module(dec,boundary)
        self.batch=batch
        self.patch=replace_values
        self.expected=expected
        self.hook=None
        self.state=None
        self.nontarget_exact=None
        self.called=0

    def __enter__(self):
        self.hook=self.module.register_forward_pre_hook(self.visit,with_kwargs=True)
        return self

    def __exit__(self,*_):
        self.hook.remove()

    def visit(self,_module,args,kwargs):
        self.called+=1
        require(self.called==1, "edit boundary did not execute once")
        from_arg=bool(args)
        if not from_arg:
            require("hidden_states" in kwargs,"unrecognized registered positional hook argument")
        hidden=args[0] if from_arg else kwargs["hidden_states"]
        b=self.batch
        row,pos=b.target_rows,b.target_positions
        require(hidden.ndim==3 and hidden.shape[:2]==b.ids.shape and hidden.dtype==self.dec.torch.bfloat16
                and row.shape==pos.shape and row.ndim==1 and len(row)>0
                and bool(((row>=0)&(row<hidden.shape[0])&(pos>=0)&(pos<hidden.shape[1])).all()),
                "fixed target predecessor no longer aligns to original BF16 carrier")
        flat=row*hidden.shape[1]+pos
        require(flat.numel()==flat.unique().numel() and bool(b.valid[row,pos].all()),
                "duplicate edit or padding coordinate in planned carrier")
        self.state=hidden[row,pos].detach()
        if self.expected is not None:
            require(raw_equal(self.dec.torch,self.state,self.expected),
                    "predecessor state differs from historical same-carrier replay")
        if self.patch is None:
            return None
        torch=self.dec.torch
        if isinstance(self.patch,str):
            require(self.patch=="exact_noop","unknown named edit control")
            patch=self.state.float().to(torch.bfloat16)
        else:
            patch=self.patch
        require(patch.shape==self.state.shape and patch.dtype==hidden.dtype and patch.device==hidden.device,
                "coordinate patch left original device, BF16 type or selected shape")
        updated=hidden.clone()
        updated[row,pos]=patch
        keep=torch.ones_like(b.valid)
        keep[row,pos]=False
        self.nontarget_exact=raw_equal(torch,updated[keep],hidden[keep])
        require(self.nontarget_exact and raw_equal(torch,updated[row,pos],patch),
                "edit changed non-target bits or failed to set every requested coordinate")
        if from_arg:
            return (updated,*args[1:]),kwargs
        return args,{**kwargs,"hidden_states":updated}


def apply(dec,boundary,batch,mode,replacement=None,expected=None):
    with FixedPredecessorEdit(dec,boundary,batch,replacement,expected) as scope:
        logits=dec.logits(batch,mode)
    require(scope.called==1 and scope.state is not None and (scope.nontarget_exact or replacement is None),
            "fixed coordinate call did not finish as designed")
    return logits,scope.state
