"""Compact table for the frozen experiment. No model selection."""
from pathlib import Path
import csv
def rows(name):
 with Path(name+'.csv').open() as f:return list(csv.DictReader(f))
starts=rows('starts')
curve={(z['arm'],z['step']):z for z in rows('curve')}
out=[]
for name,arm,lam,mu in [('Spline','S',1,0),('Full + linear','M',1,.5),('Half only','H',.5,0),('ReLU','R',.5,.5)]:
 v=[float(z['first_sign_disagreement']) for z in starts if z['arm']==arm and z['step']=='1']
 assert len(v)==144
 row=dict(name=name,arm=arm,absolute_weight=lam,linear_weight=mu,gradient_sign_disagreement=sum(v)/144,nonlinear_rms_1=curve[arm,'1']['nonlinear_rms'])
 for step in ('32','128'):
  for key in ('key','nll','unseen','product_share'):
   row[f'{key}_{step}']=curve[arm,step][key]
 out.append(row)
with open('summary.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
