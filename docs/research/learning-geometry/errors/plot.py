"""Read the follow-up tables and draw the reported means and simultaneous intervals."""
from pathlib import Path
import csv,html
base=Path(__file__).parent
def read(n):return list(csv.DictReader((base/'projected'/n).open()))
D={(q['world'],q['arm'],int(q['step'])):q for q in read('summary.csv') if q['shift']=='reversed'}
def effects(filename):return {(q['world'],q['reference']):q for q in read(filename)}
e=effects('decisions.csv');f=effects('familiar.csv')
o=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="818" role="img" viewBox="0 0 1120 818">','<title>A correction against shortcuts helps early in training</title>','<desc>The projected objective beats ordinary spline training at step 32 but the gap nearly disappears by step 96. Both trail a bilinear score on the positive signal at step 32.</desc>']
ink='#102d42';muted='#426078';green='#007468';rust='#b74920';purple='#6652a5';blue='#35678e';ice='#edf4f7';white='#ffffff'
def rect(x,y,w,h,c):o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def line(x,y,u,v,c,w=2):o.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,r):o.append(f'<circle cx="{x}" cy="{y}" fill="{c}" r="{r}"/>')
def txt(x,y,q,s=18,c=ink,b=0,a='start'):o.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{s}" font-weight="{700 if b else 400}" fill="{c}" text-anchor="{a}">{html.escape(q)}</text>')
rect(0,0,1120,818,white)
txt(32,33,'KAM     /     LEARNING THE GEOMETRY OF RETRIEVAL',16,green,1)
txt(1088,33,'24 SIMULATED TRAINING PANELS',16,muted,1,'end')
txt(32,82,'The shortcut fades sooner. The final gap is small.',40,ink,1)
txt(32,117,'The useful clue agrees with a shortcut 87.5% of the time in training. Here that falls to 12.5%.',22,muted)
rect(24,144,1072,334,ice)
txt(48,180,'Correct addresses after reversal',24,ink,1)
txt(1068,180,'Positive signal   /   Calibrated forecasts',18,muted,0,'end')
for x,k in [(530,16),(748,32),(965,96)]:
 txt(x,216,'Update '+str(k),18,ink,1,'middle')
for i,(m,title,color) in enumerate([('SM','Original penalty',rust),('SO','Ordinary spline',blue),('PW','Projected penalty',green),('BO','Bilinear dot',purple),('ridge','Pairwise regression',muted)]):
 y=248+i*43;txt(48,y+6,title,20,color,1)
 for x,k in [(530,16),(748,32),(965,96)]:
  q=float(D['plus',m,k]['key'])
  rect(x-106,y-8,125,16,'#d5e2e7');rect(x-106,y-8,125*q,16,color)
  txt(x+96,y+6,f'{100*q:.1f}%',18,ink,1,'end')
txt(48,464,'Regression fits once using all 28 pairwise products. Neural readers use the same 88 parameter slots.',18,muted)
txt(32,522,'How much did projection save over ordinary spline training?',26,ink,1)
txt(32,554,'Expected nats per answer, with paired intervals adjusted for 28 comparisons. Farther right is better.',20,muted)
for x,label in [(424,'Reversal at 32'),(699,'Familiar at 32'),(974,'Reversal at 96')]:
 txt(x,599,label,18,ink,1,'middle')
 line(x-78,614,x-78,739,'#91a9b4')
for j,(w,n) in enumerate([('plus','Agreement'),('minus','Disagreement'),('corrupt','Noisy training labels')]):
 y=633+43*j;txt(32,y+6,n,19,ink,1)
 for x,d,k in [(424,e,'SO32'),(699,f,'SO32'),(974,e,'SO96')]:
  r=d[w,k];avg,lo,hi=(float(r[q]) for q in ['mean','lower','upper'])
  color=green if lo>0 and r['passed']=='True' else muted
  g=lambda a:x-78+2200*a
  line(g(lo),y,g(hi),y,color,4)
  for v in [hi,lo]:line(g(v),y-6,g(v),y+6,color,2)
  dot(g(avg),y,color,6);txt(x+124,y+6,f'{avg:+.4f}',18,color,1,'end')
rect(0,756,1120,62,ink)
txt(32,795,'All early reversal comparisons passed. No final gain cleared the prespecified rule.',22,white,1)
(base/'projection.svg').write_text('\n'.join(o+['</svg>'])+'\n')
