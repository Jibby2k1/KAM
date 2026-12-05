"""Invented predictive covariance, physical chord and native R-only checks."""

from hashlib import sha256
import math

import torch
from torch.nn import functional as F

from fixture_weight_dose_score import ToyReader
from kam_live_token_factorial import LiveTokenAdapter
import score_weight_dose as scorer

from basis_fisher import measure_basis
from secant_fisher import BANDS, DIRECTIONS, EDITS, RADIUS, measure_rays, summarize_basis, weight_chords


def rejects(call, snippet):
    try:
        call()
    except ValueError as issue:
        assert snippet in str(issue),issue
    else:
        raise AssertionError("invalid synthetic Fisher inputs were accepted")


def ref_kl(stock,edited):
    p,q=(F.log_softmax(words.double(),-1) for words in (stock,edited))
    return float((p.exp()*(p-q)).sum(-1).mean().clamp_min(0.))


def artificial(r=.0625, repeats=1, scaled=1.):
    # Dyadic stock words and shifts give an exactly constant represented gauge chord.
    stock=torch.tensor([[0.,-.75,-.75],[0.,1.,1.5]],dtype=torch.float64).repeat(repeats,1)
    p=stock.softmax(-1)
    chord=torch.tensor([[[-1.,0.,2.],[4.,2.,1.]],[[1.,3.,2.],[0.,-1.,3.]],
                        [[2.,2.,2.],[-3.,-3.,-3.]]],dtype=torch.float64).repeat(1,repeats,1)*scaled
    shifted={(name+"-plus" if positive else name+"-minus"):stock+(r if positive else -r)*chord[index]
             for index,name in enumerate(DIRECTIONS) for positive in (True,False)}
    return p,stock,chord,shifted


def exact_fisher():
    radius=.0625
    p,stock,axes,issued=artificial(r=radius)
    observed=measure_rays(stock,issued,forward_kl=ref_kl,radius=radius)
    explicit=torch.zeros((3,3),dtype=torch.float64)
    for t,prob in enumerate(p):
        hessian=torch.diag(prob)-prob[:,None]*prob[None,:]
        explicit.add_(axes[:,t] @ hessian @ axes[:,t].T/len(p))
    torch.testing.assert_close(observed["fisher_gram"],explicit,atol=2e-14,rtol=0.)
    assert torch.count_nonzero(observed["fisher_gram"][2]).item()==0
    assert abs(float(observed["midpoint_centered_energy"].max()))<1e-26
    gauged={}
    for i,name in enumerate(EDITS):
        offset=torch.tensor([[.5+i],[-3.-2*i]],dtype=torch.float64)
        gauged[name]=issued[name]+offset
    moved=measure_rays(stock+torch.tensor([[2.],[-1.]],dtype=torch.float64),gauged,forward_kl=ref_kl,radius=radius)
    torch.testing.assert_close(moved["fisher_gram"],observed["fisher_gram"],atol=4e-14,rtol=0.)
    assert abs(moved["observed_forward_kl"]["full-plus"]-observed["observed_forward_kl"]["full-plus"])<1e-13
    short=measure_rays(stock,issued,forward_kl=ref_kl,radius=radius)
    _,long_stock,_,long_edit=artificial(r=radius,repeats=6,scaled=2.)
    long=measure_rays(long_stock,long_edit,forward_kl=ref_kl,radius=radius)
    summary=summarize_basis([(BANDS[0],short)]*8+[(BANDS[1],long)]*8,radius=radius)
    assert summary["pooled"]["answer_token_rows"]==8*2+8*12
    assert math.isclose(summary["pooled"]["fisher_diagonal"][0],float(explicit[0,0])*2.5,abs_tol=1e-12)
    assert summary["pooled"]["fisher_correlations"][2][0] is None
    assert summary["pooled"]["by_direction"]["sham"]["observed_over_quadratic"] is None
    assert summary["pooled"]["by_direction"]["full"]["quadratic_prediction"]==.5*radius**2*summary["pooled"]["fisher_diagonal"][0]
    assert summary["pooled"]["by_direction"]["full"]["sign_mean_observed_kl"]>0.
    rejects(lambda:summarize_basis([(BANDS[0],short)]*16),"eight articles per width band")
    rejects(lambda:measure_rays(stock,{k:v for k,v in issued.items() if k!=EDITS[-1]},forward_kl=ref_kl),"six signed")
    bad=dict(issued)
    bad["full-plus"]=stock.clone()
    bad["full-plus"][0,0]=float("nan")
    rejects(lambda:measure_rays(stock,bad,forward_kl=ref_kl),"finite paired")


def physical_gram():
    stock=torch.zeros((2,3),dtype=torch.bfloat16)
    axes=torch.eye(6,dtype=torch.float64)[:3].reshape(3,2,3)
    ideals={name:axes[i].clone() for i,name in enumerate(DIRECTIONS)}
    issued={name+("-plus" if plus else "-minus"):(stock.double()+(1. if plus else -1.)*RADIUS*ideal).bfloat16()
            for name,ideal in ideals.items() for plus in (True,False)}
    result=weight_chords(stock,issued,ideals)
    exact=torch.tensor(float(issued["full-plus"][0,0])/RADIUS,dtype=torch.float64)
    gram=torch.tensor(result["represented_chord_gram"],dtype=torch.float64)
    torch.testing.assert_close(gram,torch.eye(3,dtype=torch.float64)*exact.square(),atol=1e-15,rtol=0.)
    assert all(abs(row[i]-1.)<1e-14 for i,row in enumerate(result["represented_to_ideal_cosines"]))
    error=torch.eye(3,dtype=torch.float64)*(exact.square()-1.)
    torch.testing.assert_close(torch.tensor(result["represented_minus_ideal_weight_gram"],dtype=torch.float64),error)
    assert math.isclose(result["weight_gram_discrepancy_frobenius"],float(error.norm()))
    bad=dict(issued)
    bad["sham-plus"]=stock.clone()
    bad["sham-minus"]=stock.clone()
    bad["sham-minus"][0,2]=-0.
    assert not torch.equal(bad["sham-plus"].view(torch.int16),bad["sham-minus"].view(torch.int16))
    rejects(lambda:weight_chords(stock,bad,ideals),"represented chord norm")


def actual_r_only():
    torch.manual_seed(43)
    model=ToyReader().eval().requires_grad_(False)
    archive=LiveTokenAdapter(4,"top4-silu",519).eval().requires_grad_(False)
    with torch.no_grad():
        archive.up.weight.copy_(torch.randn_like(archive.up.weight)/32)
        archive.query_out.weight.copy_(torch.randn_like(archive.query_out.weight)/16)
    stock=archive.up.weight.detach().bfloat16().contiguous()
    issued={}
    for index,name in enumerate(EDITS):
        issued[name]=stock.clone()
        issued[name][index//2,index]=(stock[index//2,index].double()+(.05 if index%2==0 else -.05)).bfloat16()
    original=scorer.archived_score.scoring_function(model,model.model.block,lambda:torch.autocast("cpu",dtype=torch.bfloat16))
    rows=[{"id":sha256(f"invented basis {i}".encode()).hexdigest(),"width_band":BANDS[i//8],
           "prompt_width":(2400 if i<8 else 4100)+i,"target":[3,4][:i%2+1],
           "views":{"R":[1, (i%5)+4, 3, 4, 7, 9],"I":[-1],"S":[-2]}} for i in range(16)]
    calls=[]
    def read(words, target, adapter=None):
        assert bool((words>=0).all()) and adapter is not None
        calls.append((len(words),len(target)))
        return original(words,target,adapter)
    for route in scorer.ROUTES:
        calls.clear()
        value,technical=measure_basis(rows,archive,issued,model,read,route,device="cpu")
        assert technical["native_b1_count"]==len(calls)==114 and technical["stock_exact_canaries"]==2
        assert technical["only_removed_view_scored"] and not technical["score_words_serialized"]
        assert technical["stock_canary_prompt_widths"]==[2400,4115]
        assert value["pooled"]["articles"]==16 and value["pooled"]["answer_token_rows"]==24
        assert all(term["articles"]==8 for term in value["by_width"].values())
        assert all(row["id"] not in repr(value) for row in rows)
        assert not model.model.block._forward_hooks


if __name__=="__main__":
    torch.set_num_threads(1)
    exact_fisher()
    physical_gram()
    actual_r_only()
    print("Invented fixed-role native Fisher passed exact covariance, gauge-null and PSD, 114 R-only calls per route, and zero-chord rejection.")
