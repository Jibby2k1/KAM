"""Independent dense check for all swapped distributions and diagnostic identities."""
from types import SimpleNamespace
import json
import torch
from source_binding import LIVE,MAIN,SWAPS
from split_forecast import distributions,decompose


def run():
    torch.manual_seed(731211)
    n,vocab=47,17
    p=torch.randn(n,vocab,dtype=torch.float64).softmax(1)
    q=torch.randn(n,vocab,dtype=torch.float64).softmax(1)*(1+2e-9)
    support=torch.rand(n,vocab)>.5
    support[0],support[1],support[2]=False,True,False
    support[2,0]=True
    rows,tokens=support.nonzero(as_tuple=True)
    mass=(p*support).sum(1)
    z=torch.randn_like(p)
    corrected=p*support*z.exp()
    corrected=corrected*(mass/corrected.sum(1).clamp_min(1e-30))[:,None]
    features=torch.randn(n,vocab,8,dtype=torch.float64)
    panel=SimpleNamespace(native_dist=p,stock_dist=q,row=rows,token=tokens,mass=mass,
        support=support,stock_in=(q*support).sum(1),stock_out=(q*~support).sum(1),
        features=features[support],corrected=corrected[support])
    weights={k:torch.randn(6,dtype=p.dtype) for k in LIVE}
    affine=lambda x:x[:,0]*2
    forecasts,error=distributions(panel,weights,affine)
    raw=corrected*torch.exp(features[:,:,:6]@weights['full'])
    normalized=q/q.sum(1,keepdim=True)
    expected=torch.where(support,raw*((normalized*support).sum(1)/raw.sum(1).clamp_min(1e-30))[:,None],normalized)
    torch.testing.assert_close(forecasts[MAIN],expected,atol=1e-13,rtol=0)
    for name in SWAPS:
        assert torch.equal(forecasts[name][~support],forecasts['stock'][~support])
    # Check every possible label, including the empty, full and one-key cases.
    worst=0.
    for y in range(vocab):
        _,_,_,drift=decompose(panel,forecasts,torch.full((n,),y,dtype=torch.long))
        worst=max(worst,drift)
    forecasts[MAIN][0,0]*=.99
    try:
        decompose(panel,forecasts,torch.zeros(n,dtype=torch.long))
    except AssertionError:
        pass
    else:
        raise AssertionError('Corrupted miss passed')
    return {'rows':n,'checked_targets':n*vocab,'max_normalization_error':error,
            'max_identity_error':worst,'empty_singleton_full':True,
            'dense_reference':True,'changed_miss_rejected':True}


if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
