"""Form normalized distributions before consulting next-token labels."""
import torch
from metric import tilted
from source_binding import ARMS, LIVE, MAIN, SWAPS

PARTS = ('binary','inside','outside','renormalization')


def distributions(panel,weights,affine):
    native=panel.native_dist
    row,token=panel.row,panel.token
    norm=panel.stock_in+panel.stock_out
    stock=panel.stock_dist/norm[:,None]
    support_mass=panel.stock_in/norm
    assert torch.equal(panel.mass>0,support_mass>0)
    base=panel.corrected/panel.mass[row]
    design=panel.features[:,:6].double()
    assert set(weights)==set(LIVE)
    shifts={k:design@v for k,v in weights.items()}
    shifts['metadata_affine']=affine(panel.features)
    conditional={k:tilted(base,s,row,len(norm))[0] for k,s in shifts.items()}
    conditional.update(native=native[row,token]/panel.mass[row],scalar=base)
    result={'native':native,'stock':stock}
    for k,values in conditional.items():
        target=stock.clone()
        target[row,token]=support_mass[row]*values
        result[k+'_stock']=target
    full=native.clone()
    full[row,token]=panel.mass[row]*conditional['full']
    result['full']=full
    assert set(result)==set(ARMS)
    totals=torch.stack([v.sum(1) for v in result.values()])
    error=float((totals-1).abs().max())
    assert error<1e-11 and all(torch.isfinite(v).all() and (v>=0).all() for v in result.values())
    outside=~panel.support
    for k in SWAPS:
        assert torch.equal(result[k][outside],stock[outside])
    assert torch.equal(full[outside],native[outside])
    return result,error


def decompose(panel,forecasts,labels):
    # True labels are used only after forecasts have been materialized.
    i=torch.arange(len(labels),device=labels.device)
    hit=panel.support[i,labels]
    values={k:v[i,labels] for k,v in forecasts.items()}
    assert all((v>0).all() for v in values.values())
    for name in SWAPS:
        assert torch.equal(values[name][~hit],values['stock'][~hit])
    event=torch.where(hit,panel.mass,1-panel.mass)
    norm=panel.stock_in+panel.stock_out
    stock_event=torch.where(hit,panel.stock_in,panel.stock_out)/norm
    assert (event>0).all() and (stock_event>0).all()
    loss={k:-v.log() for k,v in values.items()}
    binary=event.log()-stock_event.log()
    conditional=(values['full']/event).log()-(values['stock']/stock_event).log()
    inside=torch.where(hit,conditional,0.)
    outside=torch.where(hit,0.,conditional)
    recover=torch.stack((loss['stock']-loss['full']-binary-inside-outside,
                         loss['stock']-loss[MAIN]-inside,
                         loss['full']-loss[MAIN]+binary+outside,
                         loss['stock']+panel.stock_dist[i,labels].log()-norm.log()))
    error=float(recover.abs().max())
    assert error < 1e-10
    return hit,loss,dict(binary=binary,inside=inside,outside=outside,renormalization=-norm.log()),error
