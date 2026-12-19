"""Cross-check arithmetic on the published tables with standard Python."""
from pathlib import Path
import csv,math
root=Path(__file__).resolve().parent
def rows(f):
 with (root/f).open() as d:return list(csv.DictReader(d))
def check(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
M=rows('training/means.csv')
assert len(M)==240
G={}
for r in M:
 check(r['ppl'],math.exp(float(r['nll'])))
 check(r['bpb'],sum(float(r[key+'_bpb']) for key in ['hit','miss','inactive']))
 if r['family'] in ('Web','Technical'):
  assert [int(r[k]) for k in ('bytes','tokens','hits')]==([32768,10920,570] if r['family']=='Web' else [102720,34863,1488])
 if r['step']=='216':G[r['family'],r['arm']]=float(r['bpb'])
sw={(r['family'],r['model'],r['field']):r for r in rows('swap/means.csv')}
assert len(sw)==36
for r in sw.values():check(float(r['key'])-float(r['sham']),r['difference'])
for study,count in [('training',36),('swap',16)]:
 a=rows(study+'/decisions.csv');assert len(a)==count
 for r in a:
  f=r['family']
  if study=='training':
   m=G[f,r['reference']]-G[f,r['arm']]
   check(m,r['gain'])
   p,n=r['positive'],r['negative'];l,h=r['delete_min'],r['delete_max']
   verdict=['benefit','harm']
  else:
   def z(k,n='difference'):return float(sw[f,r['model'],k][n])
   for k in 'MS':check(z(k+'_suppression'),z(k+'_body')+z(k+'_head'))
   m={'key':z('M_suppression','key'),'net':z('M_suppression'),'net_vs_short':z('M_suppression')-z('S_suppression'),'orthogonal':z('M_orthogonal')}[r['test']]
   check(r['mean'],m)
   p,n=r['pos'],r['neg'];l,h=r['del_min'],r['del_max']
   verdict=['positive','negative']
  yes=m>=.001 and float(r['low'])>0 and int(p)>=5 and float(l)>0
  no=m<=-.001 and float(r['high'])<0 and int(n)>=5 and float(h)<0
  assert r['decision']==(verdict[0] if yes else verdict[1] if no else 'unresolved')
s=rows('swap/support.csv')
assert int(s[0]['retained'])==2420 and sum(int(r['retained']) for r in s[1:])==6978
assert len(rows('population/decisions.csv'))==38 and all(r['passed']=='True' for r in rows('population/decisions.csv'))
check((1-10/33)*2/23,10/33/5)
check(.85*(8/17)+.15,.55)
print('Verified 240 language summaries, 52 effect estimates and decisions, prefix decompositions and population checks.')
pos=rows('position/means.csv')
assert len(pos)==16
js={}
for r in pos:
 check(r['selectivity'],float(r['key'])-float(r['sham']))
 js[r['family'],r['arm']]=float(r['selectivity'])
t=rows('position/decisions.csv');assert len(t)==22
for r in t:
 f=r['family']
 k=r['test']
 v=-js[f,'D2'] if k=='negative_D2' else sum((-1)**i*js[f,y] for i,y in enumerate(k.split('-')))
 check(v,r['mean'])
 yes=v>=.001 and float(r['low'])>0 and int(r['positive'])>=5 and float(r['del_min'])>0
 no=v<=-.001 and float(r['high'])<0 and int(r['negative'])>=5 and float(r['del_max'])<0
 assert r['decision']==('positive' if yes else 'negative' if no else 'unresolved')
calendar=rows('training/calendar.csv')
assert len(calendar)==18 and all(r['registered']==r['sensitivity'] for r in calendar)
print('Verified 22 position comparisons and 18 calendar sensitivity decisions.')
