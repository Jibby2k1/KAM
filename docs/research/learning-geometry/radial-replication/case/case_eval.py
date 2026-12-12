import torch as t
@t.no_grad()
def terms(z,y,group,news):
 z=z.double()
 lp=t.log_softmax(z,-1)
 logmass=t.stack([t.logsumexp(lp[...,mask],dim=-1) for mask in [~group,group]],-1)
 up=group[y]
 mass=news[group].sum()
 binary=-logmass.gather(-1,up.long().unsqueeze(-1)).squeeze(-1)
 full=-lp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
 within=full-binary
 fixed=-t.where(up,mass,1-mass).log()
 fallback=t.where(up,-(news[y]/mass).log(),within)
 assert logmass.logsumexp(-1).abs().max()<1e-10
 return t.stack([full,binary,within,fixed+within,fixed+fallback],-1)
