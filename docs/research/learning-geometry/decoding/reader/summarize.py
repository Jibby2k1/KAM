from collections import defaultdict
import csv,os
import numpy as np
assert __debug__
os.umask(0o077)
def read(name):
 with open(name+'.csv',newline='') as f: yield from csv.DictReader(f)
def write(name,header,rows):
 with open(name+'.csv','x',newline='') as f:
  c=csv.writer(f);c.writerow(header.split());c.writerows(rows)
def index(d,fields='block start step world arm shift'):return tuple(d[v] for v in fields.split())
def gather(d,s):return np.array([float(d[z]) for z in s.split()])
metrics='bayes mutual_info captured net_nll free_nll span_gap head_gap'
cols=metrics.split()
raw={index(r):gather(r,metrics) for r in read('units')}
assert len(raw)==24*3*5*4*2*3
pool=defaultdict(dict)
for k,v in raw.items():pool[k].update(zip(cols,v))
n=0
for r in read('heads'):
 k=index(r)
 name=r['features']+'_'+r['head']
 assert name not in pool[k]
 pool[k][name]=float(r['nll'])
 n+=1
assert n==24*3*2*4*2*3*12
idx=defaultdict(lambda:np.full((24,3),np.nan))
for (block,start,step,world,arm,shift),data in pool.items():
 for m,v in data.items():
  idx[int(step),world,arm,shift,m][int(block),int(start)]=v
for a in idx.values():assert np.isfinite(a).all()
write('means','step world arm shift metric mean',[(*k,v.mean()) for k,v in sorted(idx.items())])
sel=np.random.default_rng(780123).integers(0,24,(40000,24))
out=[]
for world in ['plus','minus','corrupt','null']:
 for arm in ['BO','BW']:
  for shift in ['reversed','neutral','familiar']:
   def val(m='net_nll',s=96,arm=arm):return idx[s,world,arm,shift,m].mean(1)
   base=val()
   other=[(m,base-val(m)) for m in cols[4:5]+[f'{g}_{h}' for g in ['frozen','initial','full'] for h in ['sq0','ce0','sq1','ce1']]]
   for h in ['sq','ce']:
    for g in ['frozen','full']:
     other.append((g+'_'+h+'_drop_linear',val(g+'_'+h+'1')-val(g+'_'+h+'0')))
    for add in ['0','1']:
     other.append(('expand_'+h+add,val('frozen_'+h+add)-val('full_'+h+add)))
   for name,delta in other:
    low,high=np.quantile(delta[sel].mean(1),[.025,.975])
    out.append((world,arm,shift,name,delta.mean(),low,high))
   if arm=='BW' and (shift=='reversed' or world=='plus'):
    print(world,shift,'BW step 96')
    print(' '.join(f'{m} {val(m).mean():.5f}' for m in ['net_nll','free_nll','bayes','captured']+[z[0] for z in other[1:13]]))
   if arm=='BW' and world=='plus' and shift=='neutral':
    for step in [0,1,16,32,96]:print('neutral',step,*[round(val(m,step).mean(),5) for m in cols])
   for h in ['sq','ce']:
    for t in ['0','1']:
     assert abs(val('full_'+h+t)-val('full_'+h+t,32,'BO')).max()<1e-12
write('contrasts','world arm shift change saved low high',out)
