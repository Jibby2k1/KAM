"""Standard library checks of aggregate means, decision thresholds and arithmetic."""
from pathlib import Path
from math import log,exp
import csv,statistics as s
base=Path(__file__).resolve().parent
assert __debug__
def rows(path):return list(csv.DictReader((base/(path+'.csv')).open()))
def eq(a,b):assert abs(float(a)-float(b))<1e-10,(a,b)
for r in rows('example/exact'):
 d=float(r['delta']);eq(r['ab'],d);eq(r['joint_collision'],(1+4*d*d)/8)
 eq(r['correct_nats'],(.5+d)*log(1+2*d)+(.5-d)*log(1-2*d))
for r in rows('example/kernels'):
 d=float(r['delta']);w=float(r['sigma'])
 eq(r['squared_conditional_moment'],d*d*(1-exp(-2/w**2))**2/4)
 eq(r['unscaled_error_potential'],.5+.5*exp(-.5/w**2))
 eq(r['correntropy_zero'],exp(-.125/w**2))
for rho in (.75,.8,-.5):
 for delta in (-.2,.2):
  for u,c in [(0,.25),(-.1,.1),(.2,0)]:
   err=delta-u
   G=err**2-(err-rho*c)**2
   eq(c*c+2*rho*c*err,G+(1+rho**2)*c*c)
   eq(err-rho*c-rho*(rho*err-c),err*(1-rho*rho))
print('Exact distributions, three kernel widths and risk identities agree.')
for prefix,shift,expected in [('direct','reversed',6),('projected','reversed',22),('projected','familiar',14)]:
 direct=prefix=='direct'
 n=16 if direct else 24
 outcomes=rows(prefix+('/decisions' if shift=='reversed' else '/familiar'))
 assert len(outcomes)==(25 if direct else 28)
 paired=rows(prefix+('/paired' if shift=='reversed' else '/fam_blocks'))
 assert len(paired)==n*len(outcomes)
 tab={(r['world'],r['arm'],int(r['step']),r['shift']):r for r in rows(prefix+'/summary')}
 for r in outcomes:
  w,k=r['world'],r['reference']
  marg=.005 if direct or not k.endswith('32') else .01
  v={int(q['block']):float(q['value']) for q in paired if q['world']==w and q['reference']==k}
  assert len(v)==n
  p=sum(x>0 for x in v.values())
  avg=s.mean(v.values())
  eq(avg,r['mean']);eq(p,r['positive'])
  ok=float(r['upper'])<.005 if 'cost' in k else avg>=marg and p>=3*n//4 and float(r['lower'])>0
  assert str(ok)==r['passed']
  main='SM' if direct else 'PW'
  def loss(a,step=96,field='nll',view=shift):return float(tab[w,a,step,view][field])
  def gain(c,t=96,f='nll',h=shift):return loss(c,t,f,h)-loss(main,t,f,h)
  if k=='rare_cost':d=-gain('SO',96,'rare','familiar')
  elif k=='null_cost':d=-gain('SO')
  elif k=='cue':d=loss(main,96,'flipA')-loss(main,96,'flipN')
  elif k=='selective':d=gain('SO',96,'flipN')-gain('SO',96,'flipA')
  else:d=gain(k) if direct else gain(k[:-2],int(k[-2:]))
  eq(avg,d)
 assert sum(r['passed']=='True' for r in outcomes)==expected
 for r in tab.values():eq(exp(float(r['nll'])),r['ppl'])
 print(prefix,shift,expected,'of',len(outcomes),'passed')
T=rows('projected/tangent')
assert len(T)==168
assert all(float(q['linear'])<1e-10 and float(q['cross_C'])>0 for q in T if q['arm']=='PW')
curves={(r['arm'],int(r['step'])):float(r['key']) for r in rows('steps/curve')}
for r in rows('steps/contrasts'):
 if r['contrast'] in ('S-Re','S-R','S-Rp'):
  a,b=r['contrast'].split('-');t=int(r['step'])
  eq(curves[a,t]-curves[b,t],r['estimate'])
print('Full and excluded slopes, optimizer contrasts and score denominators checked.')
B={(r['world'],r['arm'],r['shift'],r['step']):r for r in rows('bilinear/summary')}
events=rows('bilinear/decisions')
assert len(events)==26
for q in events:
 w,k,shift,step,field=(q[x] for x in ['world','kind','shift','step','metric'])
 value=lambda a:float(B[w,a,shift,step][field])
 d=value(q['ref'])-value('BW')
 if k=='safety':d=-d
 eq(d,q['mean'])
 lo,hi=float(q['lower']),float(q['upper'])
 if k=='safety':ok=hi<.005
 elif k=='equiv':ok=max(abs(lo),abs(hi))<.005
 else:ok=(lo>0 and int(q['positive'])>=18 and d>=(.01 if k=='early' else .005))
 assert str(ok)==q['passed']
for k,n,m in [('early',8,9),('persist',0,3),('safety',11,11),('equiv',3,3)]:
 v=[r for r in events if r['kind']==k]
 assert len(v)==m and sum(r['passed']=='True' for r in v)==n
print('Fresh bilinear study. Verified all 26 means and thresholds.')
