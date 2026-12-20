"""Replay identities and verdicts from aggregate tables with standard Python.
The original fits, per-source data and resampling draws stay outside this release.
"""
from pathlib import Path
import csv, itertools as it, math, collections, sys
if not __debug__:raise SystemExit('Run without -O')
root=Path(__file__).resolve().parent
def table(p):
 with (root/(p+'.csv')).open() as stream:return list(csv.DictReader(stream))
def near(a,b):
 assert abs(float(a)-float(b))<1e-9,(a,b)
def part(v):
 # Average the effect of each bit over all insertion orders.
 out=[0.,0.,0.]
 for order in it.permutations(range(3)):
  m=0
  for i in order:
   n=m|(1<<i)
   out[i]+=(v[n]-v[m])/6
   m=n
 near(sum(out),v[7]-v[0])
 return out
def decisions(section,K):
 rows=table(section+'/decisions')
 D={}
 for row in rows:
  y,lo,hi,u,v,a,b=[float(row[k]) for k in ['mean','low','high','positive','negative','delete_min','delete_max']]
  assert lo<=hi and 0<=u+v<=6
  good=y>=.001 and lo>0 and u>=5 and a>0
  bad=y<=-.001 and hi<0 and v>=5 and b<0
  flag='positive' if good else 'negative' if bad else 'unresolved'
  assert row['decision']==flag
  D[row['family'],row['kind'],row.get('reader',''),row['test']]=y
 assert len(rows)==len(D)==K
 print(section, K,dict(collections.Counter(r['decision'] for r in rows)))
 return D
def data(section):
 rows=table(section+'/means')
 for r in rows:
  near(r['ppl'],math.exp(float(r['nll'])))
  assert 0<=float(r['accuracy'])<=1
 return rows
def swap():
 outer=decisions('groups',32)
 inner=decisions('head',52)
 H=table('head/means')
 O=table('groups/means')
 assert len(H)==256 and len(O)==64
 for f,x in it.product(['Web','Technical'],'DP'):
  p={};q={}
  for donor in 'MU':
   h={(int(r['body']),int(r['head'])):float(r['BPB']) for r in H if (r['family'],r['kind'],r['arm'])==(f,x,donor)}
   o={int(r['mask']):float(r['bpb']) for r in O if (r['family'],r['kind'],r['donor'])==(f,x,donor)}
   assert len(h)==32 and len(o)==8
   p[donor]=part(o)
   q[donor]=[0.,0.,0.]
   for body,weight in enumerate([2,1,1,2]):
    near(h[body,0],o[body]);near(h[body,7],o[4+body])
    A=part([h[body,k] for k in range(8)])
    for i,v in enumerate(A):q[donor][i]+=weight*v/6
   near(sum(q[donor]),p[donor][2])
   if donor=='M':
    for i,k in enumerate('LWb'):
     near(inner[f,x,'','insert_'+k],h[0,2**i]-h[0,0])
     near(inner[f,x,'','restore_'+k],h[3,7]-h[3,7-2**i])
    near(inner[f,x,'','interaction'],h[3,7]-h[3,0]-h[0,7]+h[0,0])
    near(outer[f,x,'','insert_E'],o[1]-o[0])
    near(outer[f,x,'','restore_E'],o[7]-o[6])
  for effects,names,res in [(p,'EBH',outer),(q,'LWb',inner)]:
   for j,k in enumerate(names):
    near(res[f,x,'',k],effects['M'][j])
    near(res[f,x,'',k+'-U'],effects['M'][j]-effects['U'][j])
def calibration():
 D=decisions('calibration',56)
 A=data('calibration')
 assert len(A)==76
 for f,x in it.product(['Web','Technical'],'DP'):
  s={r['arm']:float(r['bpb']) for r in A if r['family']==f and r['kind']==x}
  assert len(s)==19
  for label,l,r in [('MM-NN_T','MMT','NNT'),('MM-NN_F','MMF','NNF'),('MM-UU_F','MMF','UUF'),('MM_R-F','MMR','MMF'),('MM_T-F','MMT','MMF'),('NN_R-F','NNR','NNF')]:
   near(D[f,x,'',label],s[l]-s[r])
  for b in 'NM':
   n,m,p,r=(s[b+k] for k in ['NF','MF','plus','minus'])
   for k,v in zip(['whole','mean','remainder','remove'],[m-n,(p-n+m-r)/2,(r-n+m-p)/2,m-r]):
    near(D[f,x,'',b+'_'+k],v)
 for r in A:
  if r['arm'][-1]=='T':near(r['change_from_raw'],0)
 assert sum(int(r['tokens']) for r in table('calibration/counts'))==45783
 assert all(0<float(r['beta']) and float(r['max_gradient'])<1e-7 for r in table('calibration/coefficients'))
def learning():
 D=decisions('learning',80);A=data('learning')
 assert len(A)==80
 for row in A:near(row['bpb'],sum(float(row[k+'_bpb']) for k in ('hit','miss','inactive')))
 for f,x,b in it.product(['Web','Technical'],'DP','NM'):
  s={r['arm']:float(r['bpb']) for r in A if (r['family'],r['kind'],r['reader'],r['update'])==(f,x,b,'216')}
  n,m,c,r,h=[s[k] for k in 'NMCRH']
  for key,z in {'M-C':m-c,'M-R':m-r,'C-N':c-n,'R-N':r-n,'R-C':r-c,'interaction':c+r-n-m,'W':(r-n+m-c)/2,'rest':(c-n+m-r)/2,'H-C':h-c,'H-R':h-r}.items():
   near(D[f,x,b,key],z)
if __name__=='__main__':
 swap()
 calibration()
 learning()
 print('All 220 signed contrasts reconstructed. Raw fits and uncertainty draws require separate records.')
