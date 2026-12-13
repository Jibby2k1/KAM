from analysis import *
base={(r['arm'],int(r['seed'])):r for r in csv.DictReader(open('angle_bound.csv'))}
out=[]
for a in 'IR':
 for s in range(46101,46110):
  with load(Path('receipts')/f'radial-{s}-{a}.npz') as d:
   v=dict(zip(fields,d['tap'][-512:].sum((0,1))))
  c=v['cos']/v['n']
  r=base[a,s]
  z=(v['x_zero']+v['y_zero'])/v['n']
  lower=max(0,(.70710-c-.70710*z)/1.70710)
  out.append(dict(arm=a,seed=s,change=c-float(r['cos']),lower=lower,rate=v['turn']/v['n']))
 print(a,np.mean([r['lower'] for r in out if r['arm']==a]))
save('precision',out)
