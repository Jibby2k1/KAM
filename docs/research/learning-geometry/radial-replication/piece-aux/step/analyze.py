"""Run from this directory. Only fit summaries are accessed."""
from pathlib import Path
import numpy as np
from itertools import product
import hashlib,csv,ast,sys

src=ast.parse(Path('run.py').read_text())
FIELDS,STEPS=[ast.literal_eval(next(n.value for n in src.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k)) for k in ('FIELDS','STEPS')]
def checked(path):
 assert Path(str(path)+'.sha256').read_text().split()==[hashlib.sha256(path.read_bytes()).hexdigest(),path.name],path
 return np.load(path,allow_pickle=False)

def observations(root,refs):
 initials={}
 trajectories=set()
 direct=remote=missing=0
 out=[]
 for d,a,s in product(('dot','radial'),'TRE',range(46101,46104)):
  name=f'{d}-{s}-{a}.npz'
  with checked(root/name) as z:
   assert tuple(z['fields'])==FIELDS and tuple(z['steps'])==STEPS
   assert z['diag'].shape==(6,len(FIELDS)) and z['rows'].shape==(128,7)
   assert z['trace'].shape==(3,) and z['trace'][0]==z['init'].item()
   assert np.isfinite(z['rows']).all() and np.isfinite(z['diag']).all()
   assert z['head'].shape==z['init'].shape==()
   pair=z['init'].item(),z['head'].item()
   assert initials.setdefault(s,pair)==pair
   for h in z['trace'][1:]:
    assert h not in trajectories
    trajectories.add(h)
   ref=refs/name
   if bool(z['verified']):remote+=1
   if ref.exists():
    with np.load(ref,allow_pickle=False) as r:
     for k in ['head','init']:np.testing.assert_array_equal(z[k],r[k])
     np.testing.assert_array_equal(z['trace'],r['trace'][:3])
     np.testing.assert_array_equal(z['rows'],r['rows'][:128])
    direct+=1
   elif not bool(z['verified']):missing+=1
   np.testing.assert_allclose(z['rows'][:,6],.1,rtol=1e-5,atol=0)
   np.testing.assert_array_equal(z['diag'][:,FIELDS.index('cos')],z['rows'][list(STEPS),3])
   np.testing.assert_allclose(z['diag'][:,FIELDS.index('before')],z['rows'][list(STEPS),0],atol=3e-6,rtol=1e-6)
   for j,v in zip(STEPS,z['diag']):
    row=dict(zip(FIELDS,v))
    assert abs(row['cos'])<=1.000001 and abs(row['step_cos'])<=1.000001
    assert min(row['native_len'],row['actual_len'])>0
    np.testing.assert_allclose(row['matched_len'],row['native_len'],rtol=1e-5,atol=0)
    for pre in ('','next_'):
     row[pre+'finite']=row[pre+'actual']-row[pre+'native']
     row[pre+'finite_matched']=row[pre+'matched']-row[pre+'native']
    out.append(dict(decoder=d,arm=a,seed=s,step=j,**row))
 assert len(set(initials.values()))==3 and len(out)==108
 print(f'18 files. Training replay verified remotely {remote}/18 and locally {direct}/18. Missing from both {missing}.')
 if missing:raise SystemExit('Need corresponding original training receipts before interpretation. Supply original folder as second argument.')
 return out

def summarize(out):
 summary=[]
 for d,a,step in product(['dot','radial','both'],['T','R','E','all'],[*STEPS,'all']):
  sub=[x for x in out if (d=='both' or d==x['decoder']) and (a=='all' or a==x['arm']) and (step=='all' or x['step']==step)]
  get=lambda k:np.array([x[k] for x in sub])
  row=dict(decoder=d,arm=a,step=step,n=len(sub),mean_cos=get('cos').mean(),mean_step_cos=get('step_cos').mean(),
           length_ratio=(get('actual_len')/get('native_len')).mean())
  def agree(key,x,y):
   eligible=(x!=0)&(y!=0)
   row[key+'_agree']=int(((np.sign(x)==np.sign(y))&eligible).sum())
   row[key+'_eligible']=int(eligible.sum())
  for suffix in ('','_matched'):
   for pre in ('','next_'):
    keys=[pre+what+suffix for what in ('linear','finite')]
    for k in keys:
     row[k+'_mnats']=1000*get(k).mean()
     row[k+'_negative']=int((get(k)<0).sum())
     agree('cos_to_'+k,-get('cos'),get(k))
    agree('linear_to_'+keys[1],get(keys[0]),get(keys[1]))
   agree('same_to_next'+suffix,get('finite'+suffix),get('next_finite'+suffix))
  for pre,k in [('','same_f32'),('next_','next_f32')]:
   agree('precision_'+pre+'finite',get(k),get(pre+'finite'))
   row[k+'_zero']=int((get(k)==0).sum())
  summary.append(row)
  if step=='all' and ((d!='both' and a!='all') or d=='both'):
   def hit(k):return f"{row[k+'_agree']}/{row[k+'_eligible']}"
   print(d,a,'N',len(sub),'cos %.5f'%row['mean_cos'])
   for suf in ('','_matched'):
    print('  '+('matched' if suf else 'actual'),end=' ')
    for pre in ('','next_'):
     k=pre+'finite'+suf
     print('%s linear/finite %.5f / %.5f mnats, agree −cos:linear %s −cos:finite %s linear:finite %s'%(
        'next' if pre else 'same',row[pre+'linear'+suf+'_mnats'],row[k+'_mnats'],hit('cos_to_'+pre+'linear'+suf),hit('cos_to_'+k),hit('linear_to_'+k)),end='  ')
    print('same:next',hit('same_to_next'+suf))
 return summary

if __name__=='__main__':
 root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('receipts')
 refs=Path(sys.argv[2]) if len(sys.argv)>2 else Path('../xpieceaux-v1/receipts')
 obs=observations(root,refs)
 for filename,rows in [('observations.csv',obs),('summary.csv',summarize(obs))]:
  with open(filename,'w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=rows[0].keys())
   writer.writeheader();writer.writerows(rows)
