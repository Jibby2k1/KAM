"""Illustrate how sign disagreements redistribute the squared distance at AdamW step one."""
from pathlib import Path
import csv,html
d=Path(__file__).resolve().parent
with open(d/'sign-aggregate.csv') as f:
 rows={float(q['epsilon']):q for q in csv.DictReader(f) if q['kind']=='D'}
assert sorted(rows)==[1e-10,1e-8,1e-6,1e-4,1e-2]
a=rows[1e-8]
values=[float(a['opposite'])/float(a['coordinates']),float(a['separation_sign_before']),float(a['separation_sign_after'])]
assert all(0<x<1 for x in values)
series=[float(rows[k]['midpoint_error']) for k in sorted(rows)]
assert max(series)<1 and min(series)>0
ink='#142f47';teal='#006d64';rust='#a33e18';gray='#485f73';pale='#f1f5f8';grid='#d3e1ea'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="640" viewBox="0 0 1140 640" role="img"><title>Which coordinates separate two AdamW steps?</title><desc>First gradients for ordinary and mixed training disagree in sign on less than three percent of parameters. These coordinates explain most of the first-step difference. Holding gradients fixed and increasing epsilon reduces the distortion of their midpoint.</desc>']
def label(x,y,msg,s=18,c=ink,b=0,align='start'):
 svg.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{align}" fill="{c}">{html.escape(msg)}</text>')
def box(x,y,w,h,c):svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def line(x,y,u,v,c=grid,w=2):svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,r,c):svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
box(0,0,1140,640,'white')
label(28,35,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,1)
label(1112,35,'DOT ATTENTION    /    SIX PAIRED STARTS',15,gray,1,'end')
label(28,86,'Which coordinates separate the two AdamW steps?',38,ink,1)
label(30,121,'Start the same reader on the same batch. Compare ordinary loss with a loss that includes memory.',20,gray)
for x in (28,580):box(x,151,532,367,pale)
label(50,192,'Gradients with opposite signs',24,ink,1)
label(50,222,'Share of the total from these coordinates',18,gray)
for j,(msg,x) in enumerate(zip(('All parameter coordinates','Squared distance between gradients','Squared distance between first steps'),values)):
 y=273+j*85
 color=teal if j<2 else rust
 label(50,y,msg,18,ink,1)
 label(536,y,f'{x:.2%}',21,color,1,'end')
 box(51,y+15,484,20,grid)
 box(51,y+15,x*484,20,color)
label(602,192,'How far does the midpoint move?',24,ink,1)
label(602,222,'Error as a share of half the distance between steps',17,gray)
for j in range(5):
 y=444-j*43
 label(655,y+6,f'{25*j}%',15,gray,0,'end')
 line(667,y,1081,y)
xp=[688+93*j for j in range(5)]
yp=[444-172*q for q in series]
for j in range(4):line(xp[j],yp[j],xp[j+1],yp[j+1],gray,3)
for i,(k,label0) in enumerate(zip(sorted(rows),['1e−10','1e−8','1e−6','1e−4','1e−2'])):
 x=xp[i];y=yp[i];c=rust if k==1e-8 else teal
 dot(x,y,7,c);label(x+(18 if i==3 else 0),y-16,f'{series[i]:.1%}',17,c,1,'middle')
 label(x,474,label0,17,c,1,'middle')
label(873,503,'AdamW stabilizer ε   /   training used 1e−8',16,gray,0,'middle')
label(29,555,'Take the midpoint of the two gradients, apply AdamW, then compare with the midpoint of the two steps.',19,ink)
label(29,587,'Zero error means they coincide. All values use the same first-batch gradients. Changing ε here applies a different',17,gray)
label(29,612,'formula to those gradients. No model was retrained for the sweep. These values describe the first update only.',17,gray)
with open(d/'sign.svg','x') as f:f.write('\n'.join(svg+['</svg>']))
