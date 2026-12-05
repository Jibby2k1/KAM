"""Finite-chord predictive Fisher geometry on three directions, with no source or model access."""

from itertools import combinations
import math

import torch
from torch.nn import functional as F


DIRECTIONS = ("full", "protected", "sham")
SIGNS = ("plus", "minus")
EDITS = tuple(f"{name}-{sign}" for name in DIRECTIONS for sign in SIGNS)
BANDS = ("2k-4k", "4k-8k")
RADIUS = .05
TOKEN_BLOCK = 8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(value):
    return bool(torch.isfinite(value).all())


def dense_keys(value, names):
    return type(value) is dict and value.keys() == set(names)


def gram_rows(positions):
    return positions @ positions.T


def check_covariance(value):
    require(value.shape == (3,3) and value.dtype == torch.float64 and finite(value)
            and torch.equal(value,value.T), "the Fisher Gram is not finite and symmetric")
    eigen=torch.linalg.eigvalsh(value)
    tolerance=1e-12*max(1., float(torch.diagonal(value).abs().max()))
    require(float(eigen.min()) >= -tolerance,"the predictive covariance is not positive semidefinite")
    return eigen


def tensor_shape(value, exemplar, *, dtype=None):
    return (isinstance(value,torch.Tensor) and value.shape == exemplar.shape
            and value.device == exemplar.device and value.dtype == (exemplar.dtype if dtype is None else dtype))


@torch.no_grad()
def measure_rays(stock, signed, *, forward_kl, radius=RADIUS):
    """Average stock-weighted centered score-chord products over native answer rows."""
    require(isinstance(stock,torch.Tensor) and stock.ndim == 2 and stock.shape[0] >= 1 and stock.shape[1] >= 2
            and stock.dtype in (torch.bfloat16,torch.float64) and finite(stock) and dense_keys(signed,EDITS)
            and all(tensor_shape(value,stock) and finite(value) for value in signed.values())
            and type(radius) is float and math.isfinite(radius) and radius>0. and callable(forward_kl),
            "complete finite paired stock and six signed answer-token logits required")
    scaled=1./(2.*radius)
    count=stock.shape[0]
    gram=torch.zeros((3,3),dtype=torch.float64,device=stock.device)
    midpoint=torch.zeros(3,dtype=torch.float64,device=stock.device)
    max_probability_error=0.
    for lower in range(0,count,TOKEN_BLOCK):
        upper=min(count,lower+TOKEN_BLOCK)
        baseline=stock[lower:upper].double()
        p=F.softmax(baseline,dim=-1)
        max_probability_error=max(max_probability_error,float((p.sum(-1)-1.).abs().max()))
        pairs=[(signed[f"{name}-plus"][lower:upper].double(),
                signed[f"{name}-minus"][lower:upper].double()) for name in DIRECTIONS]
        chords=torch.stack([(positive-negative)*scaled for positive,negative in pairs])
        even=torch.stack([((positive-baseline)+(negative-baseline))*scaled for positive,negative in pairs])
        # Subtract a fixed per-token vocabulary pivot first. In exact arithmetic this is optional,
        # but it preserves exact zero in the softmax-null direction with a constant score shift.
        chords=chords-chords[...,:1]
        even=even-even[...,:1]
        chords=chords-(chords*p).sum(-1,keepdim=True)
        even=even-(even*p).sum(-1,keepdim=True)
        weighted=(chords*p.sqrt()).reshape(3,-1)
        gram.add_(gram_rows(weighted))
        midpoint.add_((even.square()*p).sum(dim=(-1,-2)))
    require(max_probability_error<=1e-12,"the stock categorical probability normalization changed")
    fisher=gram.div(count)
    # The two off-diagonal orders may differ by a last-bit GEMM reduction.
    fisher=.5*(fisher+fisher.T)
    check_covariance(fisher)
    observed={name:float(forward_kl(stock,signed[name])) for name in EDITS}
    require(all(math.isfinite(value) and value>=0. for value in observed.values()),
            "invalid actual stock-to-edit native KL")
    return {"fisher_gram":fisher.cpu(),"observed_forward_kl":observed,"midpoint_centered_energy":midpoint.div(count).cpu(),
            "answer_tokens":count,"max_stock_probability_sum_error":max_probability_error}


@torch.no_grad()
def weight_chords(stock, issued, ideals, *, radius=RADIUS):
    """Compare three actual BF16 central weight chords to their exact ideal coordinates."""
    require(isinstance(stock,torch.Tensor) and stock.ndim==2 and min(stock.shape)>0 and
            stock.dtype==torch.bfloat16 and stock.device.type=="cpu" and finite(stock)
            and dense_keys(issued,EDITS) and dense_keys(ideals,DIRECTIONS)
            and all(tensor_shape(value,stock) and finite(value) for value in issued.values())
            and all(tensor_shape(value,stock,dtype=torch.float64) and finite(value) for value in ideals.values())
            and type(radius) is float and math.isfinite(radius) and radius>0.,
            "exact finite BF16 stock/issued words and original FP64 ideal weight directions required")
    signed_words=[issued[name].contiguous().view(torch.int16) for name in EDITS]
    require(all(not torch.equal(a,b) for a,b in combinations(signed_words,2)),"two registered weight words collapsed")
    base=stock.double().flatten()
    target=torch.stack([ideals[name].flatten() for name in DIRECTIONS])
    chords=torch.stack([((issued[f"{name}-plus"].double()-issued[f"{name}-minus"].double())/(2.*radius)).flatten()
                        for name in DIRECTIONS])
    target_norm=torch.linalg.vector_norm(target,dim=-1)
    norms=torch.linalg.vector_norm(chords,dim=-1)
    require(bool(((target_norm-1.).abs()<=2e-9).all()) and bool((norms>0.).all()),
            "the ideal unit norms or represented chord norm did not resolve")
    inner=chords @ target.T
    ideal_gram=gram_rows(target)
    represented_gram=gram_rows(chords)
    difference=represented_gram-ideal_gram
    return {"radius":radius,"direction_order":list(DIRECTIONS),
            "ideal_direction_gram":ideal_gram.tolist(),"represented_chord_gram":represented_gram.tolist(),
            "represented_minus_ideal_weight_gram":difference.tolist(),
            "weight_gram_discrepancy_frobenius":float(torch.linalg.vector_norm(difference)),
            "weight_gram_max_absolute_discrepancy":float(difference.abs().max()),
            "represented_to_ideal_inner_product":inner.tolist(),
            "represented_to_ideal_cosines":(inner/(norms[:,None]*target_norm[None,:])).clamp(-1.,1.).tolist(),
            "chord_norm":norms.tolist(),"chord_error_frobenius":torch.linalg.vector_norm(chords-target,dim=-1).tolist(),
            "issued_frobenius_by_sign":{name:float(torch.linalg.vector_norm(value.double().flatten()-base))
                                        for name,value in issued.items()}}


def _expected_shape(record):
    required={"fisher_gram","observed_forward_kl","midpoint_centered_energy","answer_tokens","max_stock_probability_sum_error"}
    require(dense_keys(record,required) and dense_keys(record["observed_forward_kl"],EDITS)
            and all(type(x) is float and math.isfinite(x) and x >= 0. for x in record["observed_forward_kl"].values())
            and type(record["answer_tokens"]) is int and record["answer_tokens"]>0
            and record["midpoint_centered_energy"].dtype==torch.float64 and record["midpoint_centered_energy"].shape==(3,)
            and finite(record["midpoint_centered_energy"]) and bool((record["midpoint_centered_energy"]>=0).all())
            and type(record["max_stock_probability_sum_error"]) is float
            and 0.<=record["max_stock_probability_sum_error"]<=1e-12,
            "complete finite basis diagnostics are required")
    check_covariance(record["fisher_gram"])


def _reduce(values, radius):
    gram=torch.stack([row["fisher_gram"] for row in values]).mean(0)
    spectrum=check_covariance(gram)
    energies=torch.stack([row["midpoint_centered_energy"] for row in values]).mean(0).tolist()
    observed={name:math.fsum(row["observed_forward_kl"][name] for row in values)/len(values) for name in EDITS}
    diagonal=torch.diagonal(gram)
    radius_approx=(.5*radius*radius*diagonal).tolist()
    budget={}
    for index,name in enumerate(DIRECTIONS):
        positive,negative=(observed[f"{name}-{sign}"] for sign in SIGNS)
        even=(positive+negative)/2.
        approx=radius_approx[index]
        budget[name]={"observed_forward_kl":{"plus":positive,"minus":negative},
                      "sign_mean_observed_kl":even,"signed_half_difference_kl":(positive-negative)/2.,
                      "quadratic_prediction":approx,"observed_minus_quadratic":even-approx,
                      "observed_over_quadratic":even/approx if approx>0. else None,
                      "centered_midpoint_energy":energies[index]}
    spread=diagonal.sqrt()
    denom=spread[:,None]*spread[None,:]
    correlations=[[float(gram[i,j]/denom[i,j]) if float(denom[i,j])>0. else None for j in range(3)] for i in range(3)]
    return {"articles":len(values),"answer_token_rows":sum(row["answer_tokens"] for row in values),
            "fisher_gram":gram.tolist(),"fisher_diagonal":diagonal.tolist(),"fisher_eigenvalues":spectrum.tolist(),
            "fisher_correlations":correlations,"by_direction":budget,
            "max_stock_probability_sum_error":max(row["max_stock_probability_sum_error"] for row in values)}


def summarize_basis(rows, *, radius=RADIUS):
    """Average answer tokens within article and then use both equally sized width strata."""
    require(type(rows) is list and len(rows)==16 and type(radius) is float and math.isfinite(radius) and radius>0.,
            "the exact balanced original 16 basis articles are required")
    grouped={name:[] for name in BANDS}
    for band,record in rows:
        require(band in grouped,"unknown rendered source context band")
        _expected_shape(record)
        grouped[band].append(record)
    require(all(len(group)==8 for group in grouped.values()),"the original basis is exactly eight articles per width band")
    return {"radius":radius,"direction_order":list(DIRECTIONS),"weighting":"equal_tokens_within_article_then_equal_articles",
            "pooled":_reduce([item for band in BANDS for item in grouped[band]],radius),
            "by_width":{band:_reduce(grouped[band],radius) for band in BANDS}}
