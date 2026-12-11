"""Compressed cutoff features and conservative decisions."""
import torch


def design(q,k,score,basis_q,basis_k,score_scale):
    u=(q@basis_q).tanh().unsqueeze(-2)
    v=torch.einsum("bhqkd,hdr->bhqkr",k,basis_k).tanh()
    product=u*v
    delta=score-score[...,:1]
    margin=(delta/score_scale).clamp(-4.,4.)
    return torch.cat((product-product[...,:1,:],margin[...,None]),-1)


def predict(x,coeff):
    return torch.einsum("bhqkr,hr->bhqk",x,coeff)


def decide(score,threshold):
    highest,rank=score.max(-1)
    return torch.where(highest>threshold,rank,torch.zeros_like(rank))
