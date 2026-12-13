from pathlib import Path
import hashlib,numpy as np,csv,itertools
def checked(p):
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 assert Path(str(p)+'.sha256').read_text().split()==[h,p.name]
 return np.load(p)
def verify():
 out=[];masks={}
 for model,arm,seed in itertools.product(['dot','radial'],'BFT',range(46101,46110)):
  name=f'{model}-{seed}-{arm}.npz'
  with checked(Path('receipts')/name) as z,checked(Path('../xpiecefisher-v1/receipts')/name) as ori:
   for k in ('head','init','trace','rows'):np.testing.assert_array_equal(z[k],ori[k])
   for p in range(2):
    values=z['site'+str(p)]
    assert values.shape==(128,28) and np.isfinite(values).all()
    d=dict(zip(z['fields'],values.T))
    prior=dict(zip(ori['fields'],ori['d2048_'+str(p)][::4,0].T))
    np.testing.assert_array_equal(d['marker'],prior['marker'])
    c=max(abs(d['c']-prior['coord']))
    n=abs(d['remove']-prior['remove'])
    assert c<1e-5 and n.max()<=.001 and n.mean()<=1e-5
    f=d['pair_f']
    assert np.min(f)>0 and np.min(d['erase_kl'])>0
    np.testing.assert_array_equal(f,d['strict_f'])
    assert (d['pair_lo']<=d['strict_lo']+1e-9).all() and (d['pair_hi']>=d['strict_hi']-1e-9).all()
    for k in ['pair','strict']:
     np.testing.assert_allclose(.5*(d[k+'_f1']+d[k+'_f2']),np.clip(f,d[k+'_lo'],d[k+'_hi']),atol=1e-8)
     if k=='strict':np.testing.assert_allclose(d[k+'_f1'],d[k+'_f2'],atol=1e-8)
     exact=(f<=d[k+'_hi'])&(f>=d[k+'_lo'])
     ratio=.5*(d[k+'_kl1']+d[k+'_kl2'])/d['erase_kl']
     valid=exact&(ratio>=.8)&(ratio<=1.25)
     masks[model,arm,seed,p,k]=valid
     fd=abs(d['fd']/f-1); orig=abs(prior['f']/f-1)
     assert max(np.median(fd),np.median(orig))<.01
     out.append(dict(model=model,arm=arm,seed=seed,panel=p,rule=k,n=128,local=exact.sum(),eligible=valid.sum(),marker=int(d['marker'].sum()),eligible_marker=int(d['marker'][valid].sum()),max_coord_error=c,max_loss_error=n.max(),mean_loss_error=n.mean(),median_fd_error=np.median(fd),max_fd_error=fd.max(),max_orig_error=orig.max()))
 assert len(out)==216
 with open('eligibility.csv','w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 for rule in ['pair','strict']:
  cells=[r for r in out if r['rule']==rule]
  print(rule,'local',sum(r['local'] for r in cells),'eligible',sum(r['eligible'] for r in cells),'minimum',min(r['eligible'] for r in cells))
 print('54 training replays verified')
 return masks
if __name__=='__main__':verify()
