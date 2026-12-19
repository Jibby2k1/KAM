"""Draw alignment and log loss from the controlled experiment."""
from pathlib import Path
import csv,html
base=Path(__file__).resolve().parent
with (base/'summary.csv').open() as f:
 data={(int(r['step']),r['arm']):r for r in csv.DictReader(f) if r['world']=='mixed' and r['shift']=='reversed'}
o=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="635" viewBox="0 0 1140 635" role="img"><title>Same interactions, opposite starts</title><desc>The signed start recovers the hidden product early. A reversed start has exactly the same initial squared projection. Their accuracy in predicting the answer catches up by step 96.</desc>']
ink='#122d43';teal='#007164';gray='#4b6376';rust='#ae461c';blue='#3159a1';pale='#f1f5f8'; grid='#d3dfe6'
def rect(x,y,w,h,c):o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def text(x,y,t,s=18,c=ink,b=0,a='start'):o.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{html.escape(t)}</text>')
def line(x,y,u,v,c,w=2):o.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,r,c):o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
rect(0,0,1140,635,'#ffffff')
text(28,34,'KAM     /     LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,1)
text(1112,34,'SIMULATION     /     32 INDEPENDENT BLOCKS',15,gray,1,'end')
text(28,87,'The right interaction can point the wrong way',40,ink,1)
text(30,122,'Flipping one vector keeps the same features within reach. It changes how quickly the model uses them.',20,gray)
arms=[('S',teal,'Signed start'),('F',rust,'Reversed start'),('R',blue,'Random start')]
for j,(_,c,lab) in enumerate(arms):
 x=36+j*254
 line(x,162,x+33,162,c,4);dot(x+16,162,5,c);text(x+48,168,lab,18,c,1)
text(1100,168,'Mixed rule   /   Reversed shortcut',17,gray,0,'end')
steps=[0,1,8,32,96]
for panel,(key,title,low,high,ticks) in enumerate([('cosine','Alignment with the hidden interaction',-1,1,[-1,-.5,0,.5,1]),('nll','Log loss per answer, lower is better',.5,.90,[.5,.6,.7,.8,.9])]):
 x0=22+557*panel
 rect(x0,196,538,322,pale)
 text(x0+20,230,title,21,ink,1)
 X=lambda i:x0+80+103*i
 Y=lambda v:452-190*(v-low)/(high-low)
 for v in ticks:
  line(x0+68,Y(v),x0+516,Y(v),gray if v==0 else grid,1)
  text(x0+57,Y(v)+5,f'{v:.1f}',16,gray,0,'end')
 for j,s in enumerate(steps):text(X(j),481,str(s),16,gray,0,'middle')
 text(x0+283,505,'Training update',16,gray,0,'middle')
 for j,(a,c,_) in enumerate(reversed(arms)):
  vals=[float(data[s,a][key]) for s in steps]
  for t in range(4):line(X(t),Y(vals[t]),X(t+1),Y(vals[t+1]),c,3)
  for t in range(5):dot(X(t),Y(vals[t]),(6-j if t==4 else 5),c)
text(29,557,'At update 8, the signed start saved 0.188 nats over a random start. At 96 the gap was 0.000014 nats.',20,ink,1)
text(29,591,'Means use the same held inputs. The random line averages three starts per block. Checkpoints have equal spacing.',18,gray)
(base/'signed.svg').write_text('\n'.join(o+['</svg>']))
