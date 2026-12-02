"""E357 exact operator scope and group-complete causal readouts."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F


WIDTH, BATCH, HEADS, DIM = 48, 64, 4, 8
SCALE, TAU = 2.8284271247461903, 1e-5
MODES = ("raw", "query_only", "requested_key_only", "nonrequested_key_only", "identity")
PATCHED = MODES[1:]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and bool(torch.equal(left.detach().contiguous().view(torch.uint8),
                                 right.detach().contiguous().view(torch.uint8))))


@dataclass(frozen=True)
class Layout:
    """Batch geometry at true sequence positions and roles after the last-token map."""
    bits: torch.Tensor
    requested: torch.Tensor
    quiet: torch.Tensor
    active: torch.Tensor

    def validate(self):
        require(self.bits.shape == (BATCH,6) and self.requested.shape == self.quiet.shape == (BATCH,2)
                and self.active.shape == (BATCH,HEADS) and self.active.dtype == torch.bool
                and self.bits.dtype == self.requested.dtype == self.quiet.dtype == torch.long
                and bool((self.bits[:,1:] > self.bits[:,:-1]).all())
                and bool(((self.bits > 0) & (self.bits < WIDTH-4)).all())
                and bool(self.active[:,0].all()) and not bool(self.active[:,2:].any())
                and all(bool(((self.bits[:,None,:] == a[:,:,None]).sum(-1) == 1).all())
                        for a in (self.requested,self.quiet))
                and bool((self.requested[:,0] != self.requested[:,1]).all())
                and bool((self.quiet[:,0] != self.quiet[:,1]).all())
                and not bool((self.requested[:,:,None] == self.quiet[:,None,:]).any()),
                "E357_requested_and_sham_coordinates_invalid")


@dataclass(frozen=True)
class Compact:
    q: torch.Tensor
    k: torch.Tensor
    scale: float


def take_compact(q,k,scale,layout):
    rows = torch.arange(BATCH,device=q.device)[:,None,None]
    heads = torch.arange(HEADS,device=q.device)[None,:,None]
    return Compact(q[:,:,-1,:].detach().clone(),
                   k[rows,heads,layout.bits[:,None,:]].detach().clone(),scale)


def role_indices(physical, bits):
    locate = physical[:,:,None] == bits[:,None,:]
    require(bool((locate.sum(-1)==1).all()),"E357_missing_one_exact_physical_bit_reference")
    return locate.long().argmax(-1)


def candidate_for(q,k,v,layout,mode,donor):
    """Patch only preregistered operand cells and verify raw-bit locality."""
    require(mode in PATCHED and donor.scale == SCALE and q.shape == k.shape == v.shape == (BATCH,HEADS,WIDTH,DIM)
            and q.device == k.device == v.device == donor.q.device == donor.k.device
            and q.dtype == k.dtype == v.dtype == donor.q.dtype == donor.k.dtype
            and donor.q.shape == (BATCH,HEADS,DIM) and donor.k.shape == (BATCH,HEADS,6,DIM),
            "E357_changed_intervention_boundary")
    row,head = layout.active.nonzero(as_tuple=True)
    new_q,new_k = q,k
    if mode in ("query_only","identity"):
        new_q = q.clone(memory_format=torch.preserve_format)
        new_q[row,head,-1,:] = donor.q[row,head,:]
        edited = torch.zeros_like(q[...,0],dtype=torch.bool)
        edited[row,head,-1] = True
        require(exact(new_q[row,head,-1,:],donor.q[row,head,:])
                and exact(new_q[~edited],q[~edited]) and new_q.stride()==q.stride(),
                "E357_query_scope_or_BF16_bits_changed")
    if mode in ("requested_key_only","nonrequested_key_only","identity"):
        pos = layout.quiet if mode == "nonrequested_key_only" else layout.requested
        local = role_indices(pos,layout.bits)
        ss,hh = row[:,None],head[:,None]
        source = donor.k[ss,hh,local[row],:]
        new_k = k.clone(memory_format=torch.preserve_format)
        new_k[ss,hh,pos[row],:] = source
        edited = torch.zeros_like(k[...,0],dtype=torch.bool)
        edited[ss,hh,pos[row]] = True
        require(exact(new_k[ss,hh,pos[row],:],source) and exact(new_k[~edited],k[~edited])
                and new_k.stride()==k.stride(), "E357_key_scope_or_BF16_bits_changed")
    require((new_q is q) == (mode in ("requested_key_only","nonrequested_key_only"))
            and (new_k is k) == (mode == "query_only"), "E357_untouched_operators_are_not_exact_objects")
    return new_q,new_k,v


class Proxy:
    def __init__(self,intercept):
        self.scaled_dot_product_attention=intercept

    def __getattr__(self,name):
        return getattr(F,name)


@torch.inference_mode()
def instrument(base,model,x,layout,*,mode="raw",donor=None):
    require(base.F is F and mode in MODES and (donor is None)==(mode == "raw")
            and all("forward" not in b.attn.__dict__ for b in model.blocks),
            "E357_nested_attention_patch_or_wrong_mode")
    chosen = (0,1) if mode == "raw" else (1,)
    keep = {}
    for where in chosen:
        attn=model.blocks[where].attn
        original=attn.forward

        def forward(h,layer=where,call=original):
            require(base.F is F and layer not in keep,"E357_instrument_dispatch_changed")
            def intercept(q,k,v,*args,**kwargs):
                require(not args and set(kwargs)=={"is_causal","scale"} and kwargs["is_causal"] is True
                        and kwargs["scale"]==SCALE and q.shape==k.shape==v.shape==(BATCH,HEADS,WIDTH,DIM)
                        and q.dtype==k.dtype==v.dtype and q.dtype in (torch.float32,torch.bfloat16),
                        "E357_stock_SDPA_arguments_changed")
                if mode != "raw":
                    qp,kp,vp=candidate_for(q,k,v,layout,mode,donor)
                    require(vp is v,"E357_value_operand_changed")
                else:
                    qp,kp,vp=q,k,v
                keep[layer]=take_compact(qp,kp,kwargs["scale"],layout)
                return F.scaled_dot_product_attention(qp,kp,vp,**kwargs)
            base.F=Proxy(intercept)
            try:
                out=call(h)
                require(layer in keep,"E357_expected_native_attention_missing")
                return out
            finally:
                base.F=F

        attn.forward=forward
    try:
        logits=model(x)
        require(set(keep)==set(chosen) and logits.shape==(BATCH,2) and bool(torch.isfinite(logits).all()),
                "E357_instrumented_prediction_changed_scope")
        return logits,keep
    finally:
        for j in chosen:
            del model.blocks[j].attn.forward
        require(base.F is F and all("forward" not in b.attn.__dict__ for b in model.blocks),
                "E357_stock_attention_restore_failed")


def _pair_slots(layout):
    first=role_indices(layout.requested,layout.bits)
    order=first[:,None,:].expand(-1,HEADS,-1).clone()
    order[:,1,:]=order[:,1,:].flip(-1)
    return order


def first_block_inert(left,right,layout):
    selected=_pair_slots(layout)
    row=torch.arange(BATCH,device=selected.device)[:,None,None]
    head=torch.arange(HEADS,device=selected.device)[None,:,None]
    return exact(left.q,right.q) and exact(left.k[row,head,selected],right.k[row,head,selected])


def scores(compact,layout):
    q=compact.q.float().cpu().numpy().astype(np.float64)
    k=compact.k.float().cpu().numpy().astype(np.float64)
    slots=_pair_slots(layout).cpu().numpy()
    row,head=np.arange(BATCH)[:,None],np.arange(HEADS)[None,:]
    all_s=SCALE*np.sum(q[:,:,None,:]*k,axis=-1)
    a,b=(all_s[row,head,slots[:,:,i]] for i in (0,1))
    d=k[row,head,slots[:,:,0]]-k[row,head,slots[:,:,1]]
    margin=SCALE*np.sum(q*d,axis=-1)
    require(np.isfinite(all_s).all() and np.allclose(a-b,margin,atol=1e-10,rtol=1e-10),
            "E357_two_logit_and_differential_dots_disagree")
    aa,bb=(slots[:,:,i] for i in (0,1))
    ids=np.arange(6)[None,None,:]
    maxima=(np.where(ids!=aa[:,:,None],all_s,-np.inf).max(-1),
            np.where(ids!=bb[:,:,None],all_s,-np.inf).max(-1))
    return margin,(a>maxima[0]+TAU,b>maxima[1]+TAU)


def geometry_check(ordinary,swapped,patched,layout):
    """Independently reconstruct the selected same-position Q/K hybrid score."""
    a,b = ordinary,swapped
    positions=_pair_slots(layout)
    row=torch.arange(BATCH,device=positions.device)[:,None,None]
    head=torch.arange(HEADS,device=positions.device)[None,:,None]
    key=lambda rec:rec.k[row,head,positions].float().cpu().numpy().astype(np.float64)
    query=lambda rec:rec.q.float().cpu().numpy().astype(np.float64)
    qa,qb=query(a),query(b)
    ka,kb=key(a),key(b)
    da,db=ka[:,:,0,:]-ka[:,:,1,:],kb[:,:,0,:]-kb[:,:,1,:]
    active=layout.active.cpu().numpy()
    expected=SCALE*np.sum(qb*da,axis=-1),SCALE*np.sum(qa*db,axis=-1)
    actual=tuple(scores(c,layout)[0] for c in patched)
    require(all(np.allclose(x[active],y[active],atol=1e-10,rtol=1e-10)
                for x,y in zip(actual,expected,strict=True)),"E357_cross_score_patch_readback_changed")
    return True


def _fresh_label_arrays(original,swapped):
    before=np.asarray(original).reshape(-1,8)
    after=np.asarray(swapped).reshape(-1,8)
    require(before.shape==after.shape==(BATCH//8,8) and set(np.unique(before))==set(np.unique(after))=={0,1}
            and np.array_equal(before!=after,np.broadcast_to([0,0,0,0,0,1,1,0],before.shape)),
            "E357_typed_unequal_first_alias_or_equality_answers_changed")
    return before,after


def _mat(x):
    return x.reshape(BATCH//8,8,HEADS)[:,:4,:2]


def equality_rate(x):
    return _mat(x).mean(axis=(1,2))


def output_reduction(results,label0,label1):
    goals=np.stack((label0,label1))
    native=np.stack([item.float().cpu().numpy().astype(np.float64).reshape(-1,8,2) for item in results])
    diff=native[:,:,:,0]-native[:,:,:,1]
    margin=(1-2*goals.astype(np.int64))*diff
    strict=margin>0
    canonical=native.argmax(-1)==goals
    ties=diff==0
    nll=np.logaddexp(0.,-margin)
    report={}
    for task,cols in (("equality",slice(0,4)),("first_alias",slice(4,8)),
                      ("first_unequal",(5,6)),("first_equal",(4,7))):
        s=strict[:,:,cols]
        report.update({
            f"{task}_strict_view_accuracy":s.mean(axis=(0,2)),
            f"{task}_canonical_view_accuracy":canonical[:,:,cols].mean(axis=(0,2)),
            f"{task}_tie_fraction":ties[:,:,cols].mean(axis=(0,2)),
            f"{task}_strict_all_both_directions":s.all(axis=(0,2)),
            f"{task}_strict_all_original_recipient":s[0].all(axis=1),
            f"{task}_strict_all_swapped_recipient":s[1].all(axis=1),
            f"{task}_answer_nll":nll[:,:,cols].mean(axis=(0,2)),
            f"{task}_signed_answer_margin":margin[:,:,cols].mean(axis=(0,2)),
        })
    return report


def batch_metrics(by_mode,layout,y0,y1,shuffled):
    before,after=_fresh_label_arrays(y0,y1)
    raw0,raw1=by_mode["raw"]
    (m0,_),(m1,_)=(scores(raw[1],layout) for raw in (raw0,raw1))
    aligned=(m0>TAU)&(m1<-TAU)
    inverted=(m0<-TAU)&(m1>TAU)
    require(shuffled.shape==(BATCH//8,) and shuffled.dtype==bool and not np.any(aligned & inverted),
            "E357_shuffled_or_antisymmetric_targets_changed")
    out={
        "source/aligned":equality_rate(aligned),
        "source/inverted":equality_rate(inverted),
        "source/shuffled":np.where(shuffled,equality_rate(inverted),equality_rate(aligned)),
        "source/aligned_signed_margin":equality_rate((m0-m1)/2),
        **{f"native_stock/{k}":v for k,v in output_reduction((raw0[0],raw1[0]),before,after).items()},
    }
    for mode,(left,right) in by_mode.items():
        (ma,(_,tb)),(mb,(ta,_))=(scores(rec[1],layout) for rec in (left,right))
        desired=(ma<-TAU)&(mb>TAU)
        out.update({
            f"{mode}/donor_rank_both":equality_rate(desired),
            f"{mode}/donor_signed_margin":equality_rate((mb-ma)/2),
            f"{mode}/donor_six_slot_top1_both":equality_rate(ta&tb),
            **{f"{mode}/{k}":v for k,v in output_reduction((left[0],right[0]),after,before).items()},
        })
    require(all(np.asarray(v).shape==(BATCH//8,) and np.isfinite(v).all() for v in out.values()),
            "E357_complete_group_metric_or_finiteness_changed")
    return out
