"""Check published tables against each other. Uses only standard Python."""
from pathlib import Path
import csv,math
root=Path(__file__).resolve().parent
def load(name):
 with open(root/name) as f:return list(csv.DictReader(f))
def close(x,y):
 if not math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10):raise ValueError((x,y))
def require(ok):
 if not ok:raise ValueError('Inconsistent evidence')
def table(which):
 records=load(which+'/means.csv')
 for r in records:
  close(math.exp(float(r['nll'])),r['ppl'])
  if r['family']=='Web':require(int(r['bytes'])==32768 and int(r['tokens'])==10920)
  if r['family']=='Technical':require(int(r['bytes'])==102720 and int(r['tokens'])==34863)
  if which=='training':close(sum(float(r[k]) for k in ['hit_bpb','miss_bpb','inactive_bpb']),r['bpb'])
 return {(r['family'],r['arm'],r.get('step','216')):r for r in records}
E=table('tilt');M=table('mixture');T=table('training')
for key in set(E)&set(M):
 for axis in ['bpb','nll','ppl']:close(E[key][axis],M[key][axis])
for r in load('scores.csv'):
 for axis in ['bpb','nll','ppl']:close(M[r['family'],r['arm'],'216'][axis],r[axis])
for d in ['Web','Technical']:
 for k in ['nll','ppl','bpb']:close(T[d,'DNN','216'][k],M[d,'none','216'][k])
 for group in [E,M,T]:
  for key,r in group.items():
   if key[0]!='Technical':continue
   for k in ['nll','bpb']:
    close(r[k],sum(float(group[x,key[1],key[2]][k]) for x in ('Godot','OpenTelemetry','Electron','CCOS'))/4)
def delta(obj,f,x,y):
 return float(obj[f,y,'216']['bpb'])-float(obj[f,x,'216']['bpb'])
tilt=load('tilt/contrasts.csv')
require(len(tilt)==20)
for r in tilt:
 if '-' in r['contrast']:
  x,y=r['contrast'].split('-');close(delta(E,r['family'],x,y),r['saved'])
mix=load('mixture/contrasts.csv')
require(len(mix)==24)
for r in mix:
 if r['arm'] not in ['rare','miss']:close(delta(M,r['family'],r['arm'],r['ref']),r['gain'])
for r in load('mixture/attribution.csv'):
 d=r['family']
 for keys,base in [(('member','within'),'linear'),(('rare','other','miss'),'linear'),(('M0member','M0within'),'M0')]:
  close(sum(float(r[k]) for k in keys),delta(M,d,'M1',base))
train=load('training/decisions.csv')
require(len(train)==20)
for r,c in zip(train,load('training/components.csv'),strict=True):
 require(all(r[k]==c[k] for k in ['family','arm','reference']))
 close(r['gain'],delta(T,r['family'],r['arm'],r['reference']))
 close(r['gain'],sum(float(c[k]) for k in ['hit_bpb','miss_bpb','inactive_bpb']))
 b=float(r['gain'])>=.001 and float(r['low'])>0 and int(r['positive'])>=5 and float(r['delete_min'])>0
 h=float(r['gain'])<=-.001 and float(r['high'])<0 and int(r['negative'])>=5 and float(r['delete_max'])<0
 require(r['decision']==('benefit' if b else 'harm' if h else 'unresolved'))
D=load('synthetic/decisions.csv')
for typ,n in [('early',4),('safety',6),('primary',2)]:
 require(sum(r['kind']==typ and r['passed']=='True' for r in D)==n)
print('Checked text denominators, perplexities, cross-study reader agreement, gain components and decision rules.')
