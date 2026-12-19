"""Which parts of the saved model contribute to the squared training gap?"""
import csv,html
from pathlib import Path
base=Path(__file__).resolve().parent
with (base/'trajectories.csv').open() as f:
 table={(r['kind'],r['stage'],r['region']):float(r['energy_fraction']) for r in csv.DictReader(f) if r['arm']=='M'}
ink='#142f47';gray='#485f73';teal='#006d64';rust='#a33e18';grid='#cddbe5';pale='#f1f5f8'
a=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="628" viewBox="0 0 1140 628" role="img"><title>Where are the parameter differences?</title><desc>Input embeddings and positions contribute less than one percent of the squared gradient difference at initialization. At step 216 they contribute nearly two thirds of the squared weight difference. These are differences in model parameters, not causal measurements.</desc>']
def text(x,y,label,s=18,c=ink,b=False,anchor='start'):
 a.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{anchor}" fill="{c}">{html.escape(label)}</text>')
def box(x,y,w,h,c):a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
box(0,0,1140,628,'white')
text(28,35,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,True)
text(1112,35,'DOT ATTENTION    /    SIX PAIRED STARTS',15,gray,True,'end')
text(28,86,'Where do the two training paths differ?',39,ink,True)
text(30,122,'Compare ordinary training and training with memory. Each bar divides their squared difference by model region.',19,gray)
blocks=[('input','Input and position',teal),('block1','Block 1','#41679a'),('block2','Block 2','#624992'),('readout','Final norm and classifier',rust)]
for x,(_,name,c) in zip((35,322,510,732),blocks):
 box(x,162,16,16,c);text(x+28,177,name,18,c,True)
for j,(key,label) in enumerate(zip(('gradient','1','64','216'),('Gradients','Step 1','Step 64','Step 216'))):
 y=214+j*76
 text(31,y+31,label,18,ink,True)
 x=215
 for k,(region,_,c) in enumerate(blocks):
  p=table['D',key,region];w=875*p
  box(x,y,w,48,c)
  if w>=62:text(x+w/2,y+30,f'{p:.1%}',17,'white',True,'middle')
  elif w>=40:text(x+w/2,y+29,f'{p:.1%}',13,'white',True,'middle')
  elif k==0:text(x-8,y+30,f'{p:.1%}',16,c,True,'end')
  else:raise ValueError(w)
  x+=w
 assert abs(x-1090)<1.e-6
box(30,518,1065,1,grid)
text(30,554,'The first bar compares gradients at the shared start. The remaining bars compare saved parameter vectors.',18,ink)
text(30,586,'Each bar shows average shares at that stage. Reparameterization can change the shares. Establishing a causal',17,gray)
text(30,611,'effect on predictions requires an intervention.',17,gray)
with open(base/'layers.svg','x') as f:f.write('\n'.join(a+['</svg>']))
