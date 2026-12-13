from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def name(i):
 return ('dot' if i//9%2 else 'radial')+'-'+str(46101+i%9)+'-'+'CCLL'[i//9]+'.npz'
def digest(a):
 return hashlib.sha256(a.tobytes()).hexdigest()
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def original(i):
 return Path('../xpiecerank-v1')/'receipts'/name(i)
def freeze():
 refs={}
 for i in range(36):
  with read(original(i)) as d:refs[name(i)]={k:digest(d[k]) for k in keys}
 with open('refs.json','x') as f:json.dump(refs,f,sort_keys=True)
def gate():
 r=Path('receipts')
 assert (r/'RUN.sha256').read_bytes()==Path('RUN.sha256').read_bytes()
 jobs=(r/'base.jobs').read_text().splitlines()
 assert jobs==Path('submitted.log').read_text().splitlines()[2:]
 acct={x[0]:x[1:] for x in [s.split('|') for s in (r/'base.accounting').read_text().splitlines()]}
 assert 0<len(jobs)==len(acct)<=8
 ids=[];seconds=0
 for line in jobs:
  job,a,ix=line.split(' ',2)
  state,exitcode,account,t,resources=acct.pop(job)
  assert state=='COMPLETED' and exitcode=='0:0' and a==account and a in ['uf-dsi','joel.harley']
  assert 'gres/gpu:l4=1' in resources and 'gres/gpu=1' in resources
  seconds+=int(t)
  runs=ast.literal_eval(ix)
  runs=[j for i in runs for j in (i%9+18*(i//9)+9,i%9+18*(i//9))]
  ids.extend(runs)
  assert (r/f'slurm-{job}.out').read_text().splitlines()==[name(i)+' complete' for i in runs]
 assert sorted(ids)==list(range(36)) and len(list(r.glob('*.npz')))==36
 for i in ids:
  with read(original(i)) as ref,read(r/name(i)) as new:
   for k in keys:
    a,b=ref[k],new[k]
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(i,k)
 print('Passed all 36 replays before score access.',len(jobs),'jobs',seconds,'L4 seconds')
if __name__=='__main__':gate()
