"""Audit the released conditional contrasts, paired starts and intervention decomposition using the standard library."""
import csv,math
from pathlib import Path
home=Path(__file__).resolve().parent
def read(name):
 with (home/name).open() as w:return list(csv.DictReader(w))
def equal(a,b):assert abs(float(a)-float(b))<1e-10,(a,b)
def mean(x):
 x=list(x)
 return sum(x)/len(x)
def check():
 starts=read('seeds.csv')
 X={(r['site'],int(r['step']),r['arm'],int(r['seed'])):r for r in starts}
 assert len(X)==len(starts)==1080
 tech=['Godot','OpenTelemetry','Electron','CCOS']
 seeds=range(7311,7317)
 for r in starts:equal(r['bpb'],float(r['active_bpb'])+float(r['inactive_bpb']))
 assert tuple(sum(int(X[i,216,'DNN',7311][f]) for i in ['Web',*tech]) for f in ['bytes','tokens','active'])==(201024,67927,16973)
 def value(site,j,a,s,key='bpb'):
  sites=tech if site=='Technical' else [site]
  return mean(float(X[i,j,a,s][key]) for i in sites)
 for r in read('summary.csv'):
  for k in ('bpb','nll','accuracy','active_bpb','inactive_bpb'):
   equal(r[k],mean(value(r['site'],int(r['step']),r['arm'],s,k) for s in seeds))
  equal(r['ppl'],math.exp(float(r['nll'])))
 for r in read('decomposition.csv'):
  def v(z):return mean(value(r['site'],int(r['step']),r['kind']+z,s) for s in seeds)
  equal(r['joint'],v('NN')-v('WW'))
  equal(r['read_only'],v('NN')-v('NW'))
  equal(r['training'],v('NW')-v('WW'))
  equal(r['removed'],v('NN')-v('WN'))
  equal(r['interaction'],v('WN')-v('WW')-v('NN')+v('NW'))
  equal(r['training'],float(r['active_training'])+float(r['inactive_training']))
  equal(r['specificity'],v('RW')-v('WW'))
 C=read('contrast.csv');assert len(C)==12
 for r in C:
  gains=[value(r['family'],216,r['reference'],s)-value(r['family'],216,r['trial'],s) for s in seeds]
  for s,g in zip(seeds,gains):equal(r['s'+str(s)],g)
  equal(r['saving'],mean(gains))
  gain=mean(gains)>=.001 and min(float(r['lower']),float(r['min_drop']))>0 and sum(v>0 for v in gains)>=5
  harm=mean(gains)<=-.001 and max(float(r['upper']),float(r['max_drop']))<0 and sum(v<0 for v in gains)>=5
  assert r['decision']==('gain' if gain else 'harm' if harm else 'unresolved')
 print('Verified scores, 1080 paired records, interventions and 12 decisions conditional on supplied source intervals and deletion bounds.')
 # Score the 32 matched switches again using the six-start averages.
 T={(r['site'],int(r['step']),r['arm']):r for r in read('means.csv')}
 metrics=['H_fine','H_coarse','A_fine','A_coarse','absbias','moment']
 C=read('choices.csv')
 for change in ['readout','training']:
  for field in metrics:
   for endpoint in ['active_bpb','bpb']:
    decisions=[]
    for site in ['Web','Technical']:
     for j in (64,216):
      for k in 'DP':
       for other in 'NW':
        x,y=[T[site,j,k+(other+i if change=='readout' else i+other)] for i in 'NW']
        delta=(float(y[field])-float(x[field]))*(1 if field.startswith('A_') else -1)
        gain=float(x[endpoint])-float(y[endpoint])
        if change=='readout':assert gain>0
        assert abs(delta)>1e-10 and abs(gain)>1e-10
        decisions.append(delta*gain>0)
    row,=[r for r in C if r['site']=='two families' and r['starts']=='mean' and r['change']==change and r['metric']==field and r['endpoint']==endpoint]
    assert len(decisions)==16 and sum(decisions)==int(row['matched'])
 checks=read('checks.csv')
 assert len(checks)==240 and all(0<float(r['lower'])<=float(r['saving'])<=float(r['upper']) for r in checks)
 print('Verified both diagnostic rankings at both endpoints for six measures, plus 240 positive vote-gain bounds.')
if __name__=='__main__':check()
