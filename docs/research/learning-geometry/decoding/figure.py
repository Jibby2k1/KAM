"""Draw the comparison from the public tables with the same units on each left-hand series."""
from pathlib import Path
import csv,html,math
base=Path(__file__).resolve().parent
def rows(n):
 with open(base/n) as f:return list(csv.DictReader(f))
def read(r):return r['arm']=='BW' and r['world']=='plus' and r['shift']=='neutral'
left={(int(r['step']),r['metric']):float(r['mean']) for r in rows('reader/means.csv') if read(r)}
right={(r['representation'],int(r['step'])):float(r['measure']) for r in rows('kernel/summary.csv') if r['arm']=='BW' and float(r['width'])==.5}
o=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="649" viewBox="0 0 1140 649" role="img"><title>What did training make easier to read?</title><desc>Across five checkpoints the true mutual information stays constant while a logistic readout improves. Rescaling features changes the raw kernel score without changing predictions. Whitening removes this difference.</desc>']
ink='#122d43';teal='#007164';gray='#4b6376';rust='#ae461c';blue='#3159a1';pale='#f1f5f8'; grid='#d3dfe6'
def rect(x,y,w,h,c):o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def text(x,y,t,s=18,c=ink,b=0,a='start'):o.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{html.escape(t)}</text>')
def line(x,y,u,v,c,w=2):o.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,r,c):o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
rect(0,0,1140,649,'#ffffff')
text(28,34,'KAM     /     LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,1)
text(1112,34,'SIMULATION     /     24 BLOCKS   ×   3 STARTS',15,gray,1,'end')
text(28,87,'What did training make easier to read?',42,ink,1)
text(30,123,'The model kept every clue from the start. Training made the relationship between two clues easier to use.',21,gray)
rect(24,152,577,370,pale);rect(618,152,498,370,pale)
text(46,187,'How much could a reader recover?',24,ink,1)
text(46,215,'Gain over a fair coin, in nats per prediction',17,gray)
text(641,187,'Same predictions, different distances',23,ink,1)
text(641,215,'Order-two kernel score after 96 updates',17,gray)
X=lambda i:101+84*i
Y=lambda a:447-a*960
S=[0,1,16,32,96]
for v in [0,.05,.10,.15,.20]:
 line(95,Y(v),443,Y(v),grid)
 text(82,Y(v)+6,f'{v:.2f}',16,gray,0,'end')
for i,t in enumerate(S):text(X(i),484,str(t),16,gray,0,'middle')
text(264,509,'Training update',16,gray,0,'middle')
for key,c,label,offset in [('mutual_info',ink,'Available',-6),('free_nll',teal,'Best reader',6),('net_nll',rust,'Actual reader',15)]:
 vals=[left[t,key] if key=='mutual_info' else math.log(2)-left[t,key] for t in S]
 for i in range(4):line(X(i),Y(vals[i]),X(i+1),Y(vals[i+1]),c,3)
 for i,v in enumerate(vals):dot(X(i),Y(v),5,c)
 text(459,Y(vals[-1])+offset,label,17,c,1)
for i,(key,c,label) in enumerate([('joint',blue,'Original units'),('joint_scaled',rust,'Rescaled units'),('joint_white',teal,'Whitened'),('scaled_white',teal,'Whitened after rescaling')]):
 y=247+63*i
 val=right[key,96]
 text(642,y,label,17,ink,1)
 rect(642,y+10,357,15,grid);rect(642,y+10,357*val/.205,15,c)
 text(1088,y+24,f'{val:.3f}',19,c,1,'end')
text(642,501,'Gaussian width is half the RMS pair distance.',16,gray)
text(29,560,'The best reader knows the true probabilities and uses the same 16 features as the trained reader.',19,ink,1)
text(29,592,'The kernel score measures similarity. It can change when we rescale the features and undo that change in the reader.',18,gray)
text(29,621,'Uniform inputs, positive two-clue rule, projected bilinear model. Five checkpoints are shown at equal spacing.',17,gray)
(base/'geometry.svg').write_text('\n'.join(o+['</svg>']))
