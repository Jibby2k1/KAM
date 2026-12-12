"""One-coordinate projections with full-distribution checks before scoring."""
import numpy as np
import torch
from token_law import prepare, scatter
from membership import columns, standard, predict, FEATURES

ARMS=('geometry','native_floor','stock_floor','combined')
FLOORS=('native_floor','stock_floor')
EPS=1e-6

def mass(probs,S):
    inside=(probs*S).sum(1)
    outside=(probs*(~S)).sum(1)
    total=inside+outside
    assert (total>0).all()
    return inside/total,outside/total,total


def geometry_distance(panel,data,native_out,learned_in,learned_out,keep):
    i,j=panel.row,panel.token
    # With p the original native law this equals p_i times the retained
    # native fraction, calculated without subtracting two numbers near one.
    residual=panel.native_dist[i,j]*learned_out[i]/native_out[i].clamp_min(1e-300)
    corrected=learned_in[i]*data['conditional'][i,j]
    deficit=scatter((residual-corrected).clamp_min(0.),i,len(keep))
    return torch.where(keep,deficit,0.)


def infer(panel,theta,params):
    data=prepare(panel,theta)
    S=data['support']; valid=data['valid']
    b,out_b,tot_b=mass(panel.native_dist,S)
    s,out_s,tot_s=mass(panel.stock_dist.double(),S)
    assert tuple(params['features'])==FEATURES and FEATURES[0]=='native_odds'
    head=params['heads']['geometry']
    assert len(head['beta'])==14 and head['dimensions']==14
    x=data['x'].cpu().numpy()
    z=data['z'].cpu().numpy()
    design=columns(standard(z,x,params['stats']),'geometry')
    # z plus 12 knots precede feature 0 in the original statistics.
    restored=design[:,8]*params['stats']['scale'][13]+params['stats']['mean'][13]
    original=predict(z,x,params)['geometry']
    logits=z+head['strength']*np.clip(design@head['beta'],-8,8)
    n=torch.as_tensor(original,device=b.device)
    learned=torch.where(valid,torch.sigmoid(n),b)
    other=torch.where(valid,torch.sigmoid(-n),out_b)
    native_check=torch.where(valid,torch.sigmoid(data['x'][:,0]),b)
    stock_check=torch.where(valid,torch.sigmoid(data['z']),s)
    err={'native_logit_recovery':float((native_check-b).abs().max()),
         'stock_logit_recovery':float((stock_check-s).abs().max()),
         'native_dense_mass':float((b-panel.mass).abs().max()),
         'native_standardization':float(np.max(np.abs(restored-x[:,0]))),
         'logit_replay':float(np.max(np.abs(original-logits))),
         'normalization':data['normalization']}
    assert max(err.values())<1e-10
    masses={'geometry':(learned,other),'combined':(s,out_s)}
    for k,lower,bottom in [('native_floor',b,out_b),('stock_floor',s,out_s)]:
        bind=learned<lower
        masses[k]=(torch.maximum(learned,lower),torch.where(bind,bottom,other))
    target=[]
    for k in ARMS:
        first,rest=masses[k]
        assert (first>=0).all() and (rest>=0).all()
        total=first*data['totals'][:,0]+rest*data['totals'][:,1]
        err['normalization']=max(err['normalization'],float((total-1).abs().max()))
        target.extend([first,rest])
    assert err['normalization']<1e-10
    # Compare q outside the support to the original native conditional.
    outside_native=(panel.native_dist*(~S))/(tot_b*out_b).clamp_min(1e-300)[:,None]
    tv=.5*((data['conditional']*(~S)-outside_native).abs()).sum(1)
    keep=valid&(learned>=b)
    deficit=geometry_distance(panel,data,tot_b*out_b,learned,other,keep)
    projected=geometry_distance(panel,data,tot_b*out_b,*masses['native_floor'],valid)
    assert torch.equal(projected[keep],deficit[keep])
    assert torch.isfinite(torch.stack((tv,deficit,projected))).all()
    assert max(float(t.max()) for t in (tv,deficit,projected))<1.+1e-10
    return data,torch.stack(target+[b,deficit,projected,tv],1),err


def aggregate(group,valid,values,h,cond,reference):
    n=len(reference['counts']['all'])
    def grouped(v):return np.bincount(group,weights=v,minlength=n).tolist()
    def counted(mask):return np.bincount(group[mask],minlength=n).tolist()
    p={k:values[:,2*j] for j,k in enumerate(ARMS)}
    b,deficit,projected,tv=values[:,-4:].T
    s=p['combined']; pred=p['geometry']
    masks={'all':np.ones_like(valid),'eligible':valid,'native_floor':valid&(pred<b),
           'stock_floor':valid&(pred<s),'meets_native':valid&(pred>=b)}
    counts={k:counted(v) for k,v in masks.items()}
    counts.update(hit=counted(h),miss=counted(~h),
        robust_native=counted(valid&(pred<b-1e-12)),robust_stock=counted(valid&(pred<s-1e-12)),
        both_floors=counted(valid&(pred<b)&(pred<s)),stock_below_native=counted(valid&(s<b)))
    assert all(counts[k]==reference['counts'][k] for k in ('all','hit','miss'))
    losses={}
    err=0.
    drift=0.
    event={}
    token={}
    for j,k in enumerate(ARMS):
        y=np.where(h,p[k],values[:,2*j+1])
        assert np.all(y>0)
        event[k]=-np.log(y)
        token[k]=-np.log(y*np.exp(-cond))
        assert np.isfinite(token[k]).all()
        err=max(err,float(np.max(abs(token[k]-cond-event[k]))))
        losses[k]={key:grouped(v) for key,v in [('event',event[k]),('token',token[k]),
                    ('hit',h*token[k]),('miss',(~h)*token[k]),('brier',(p[k]-h)**2)]}
        if k in ('geometry','combined'):
            for metric,array in losses[k].items():
                prior=reference['losses'][metric][k]
                drift=max(drift,max(abs(a-b)/m for a,b,m in zip(array,prior,counts['all'])))
    assert drift<1e-9 and err<1e-10
    for k in FLOORS:
        delta=token[k]-token['geometry']
        assert np.all(delta[~masks[k]]==0) and np.all(delta[h]<=1e-10) and np.all(delta[~h]>=-1e-10)
    parts={}
    for k,mask in masks.items():
        row={'hits':grouped(h*mask),'mass_native':grouped(b*mask),'mass_stock':grouped(s*mask),
             'mass_learned':grouped(pred*mask)}
        for key in ARMS:
            row[key]={f:grouped(v*mask) for f,v in [('token',token[key]),('event',event[key]),
                ('hit',token[key]*h),('miss',token[key]*(~h))]}
        parts[k]=row
    structure={}
    for k,mask in [('meets_native',masks['meets_native']),('projected',valid)]:
        value=deficit if k=='meets_native' else projected
        below=mask&(value>EPS)
        outside=mask&(tv>EPS)
        structure[k]={'deficit':grouped(mask*value),'outside_tv':grouped(mask*tv),
            'deficit_max':float(value[mask].max(initial=0.)),'outside_max':float(tv[mask].max(initial=0.)),
            'remembered_fail':counted(below),'outside_fail':counted(outside),
            'either_fail':counted(below|outside),'both_fail':counted(below&outside)}
    return dict(counts=counts,levels=losses,parts=parts,structure=structure,
                token_identity=err,reference_drift=drift)
