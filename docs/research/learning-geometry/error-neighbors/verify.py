"""Check the public data without importing any project modules."""
from pathlib import Path
import csv,math,statistics,subprocess,sys,tempfile
p=Path(__file__).resolve().parent
def rows(f):
 with (p/f).open() as stream:return list(csv.DictReader(stream))
def check(x):
 if not x:raise ValueError('inconsistent result')
def near(a,b):check(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-11))
def vals(t):return {(r['family'],r['arm']):r for r in rows(t+'/means.csv')}
for t,n in [('neighbors',28),('origin',38)]:
 means=vals(t)
 for r in means.values():
  near(math.exp(float(r['nll'])),float(r['ppl']))
  if r['family']=='Technical':
   for k in ('bpb','nll'):
    near(float(r[k]),statistics.mean(float(means[x,r['arm']][k]) for x in ['Electron','CCOS','Godot','OpenTelemetry']))
 starts=rows(t+'/starts.csv')
 decisions=rows(t+'/decisions.csv')
 check(len(decisions)==n and len(starts)==6*n)
 for r in decisions:
  f,a,b=r['family'],r['arm'],r['ref']
  d=float(means[f,b]['bpb'])-float(means[f,a]['bpb'])
  near(d,float(r['bpb_saved']))
  v=[float(l['gain']) for l in starts if (l['family'],l['arm'],l['ref'])==(f,a,b)]
  check(len(v)==6)
  near(statistics.mean(v),d)
  positive=d>=.001 and float(r['lower'])>0 and min(float(r['delete_min']),sorted(v)[1])>0
  negative=d<=-.001 and float(r['upper'])<0 and max(float(r['delete_max']),sorted(v)[4])<0
  check(r['decision']==('gain' if positive else 'harm' if negative else 'unresolved'))
for r in rows('neighbors/mechanism.csv'):
 near(float(r['signal'])-float(r['cost']),float(r['gain']))
 near(float(r['seen'])+float(r['new']),float(r['gain']))
 near(float(r['hit'])+float(r['miss']),float(r['gain']))
for f in ('Web','Technical'):
 near(float(vals('neighbors')[f,'D']['bpb']),float(vals('origin')[f,'F216']['bpb']))
matches=rows('distance/distances.csv')
check(len(matches)==48 and all(abs(float(m['holdrel']))<.15 and abs(float(m['calrel']))<.0001 for m in matches))
for r in rows('distance/summary.csv'):
 if r['table']=='W' and r['move'] in ('full','uniform','rms','hell'):
  z='positive' if r['move'] in ('full','uniform') else 'negative'
  check(int(r['starts_'+z])==6 and int(r['blocks_'+z])==4)
with tempfile.TemporaryDirectory() as tmp:
 out=Path(tmp)/'origin.svg'
 subprocess.run([sys.executable,str(p/'plot.py'),str(p/'neighbors/means.csv'),str(p/'origin/means.csv'),str(p/'origin/decisions.csv'),str(out)],check=True)
 check(out.read_bytes()==(p/'origin.svg').read_bytes())
print('Checked 66 paired contrasts, all mechanism partitions, 48 distance matches and chart.')
