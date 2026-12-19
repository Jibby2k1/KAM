"""Rebuild the training comparison from aggregate tables."""
from pathlib import Path
import csv,html
base=Path(__file__).resolve().parent
with (base/'training/means.csv').open() as f:
 ppl={(r['family'],r['arm']):float(r['ppl']) for r in csv.DictReader(f) if int(r['step'])==216}
with (base/'training/weights.csv').open() as f:
 weights={r['subset']:float(r['mean_weight']) for r in csv.DictReader(f) if r['arm']=='DM' and int(r['step'])==216}
o=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="660" viewBox="0 0 1140 660" role="img"><title>Memory helps prediction while reducing the learning signal</title><desc>Dot readers trained without memory perform better on their own. Adding the same memory at test reduces the gap. A correct vote can greatly reduce the training gradient.</desc>']
ink='#122d43';teal='#007164';gray='#4b6376';rust='#ae461c';blue='#3159a1';pale='#f1f5f8'; grid='#d3dfe6'
def rect(x,y,w,h,c):o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def text(x,y,t,s=18,c=ink,b=0,a='start'):o.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{html.escape(t)}</text>')
def line(x,y,u,v,c,w=2):o.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,r,c):o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
rect(0,0,1140,660,'#ffffff')
text(29,34,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,1)
text(1110,34,'DOT ATTENTION    /    SIX PAIRED STARTS',15,gray,1,'end')
text(28,88,'Memory helps at test time. What happens during training?',38,ink,1)
text(30,125,'Each line shows the same reader with memory switched off and on. Lower perplexity is better.',21,gray)
for i,(label,c) in enumerate([('Ordinary training',teal),('Trained with 15% memory',rust)]):
 x=32+i*248
 line(x,164,x+36,164,c,4);dot(x+18,164,6,c);text(x+49,170,label,18,c,1)
text(1109,170,'Two-token lookup   /   Three distinct hosts per vote set',17,gray,0,'end')
for j,(fam,label) in enumerate([('Web','Web  ·  128 hosts'),('Technical','Technical writing  ·  4 sites')]):
 left=28+j*556
 rect(left,192,528,239,pale)
 text(left+264,224,label,21,ink,1,'middle')
 for x,msg in [(left+124,'Memory off'),(left+404,'Memory on')]:
  text(x,409,msg,18,gray,1,'middle')
  line(x,246,x,370,grid,1)
 for training,c in [('N',teal),('M',rust)]:
  a,b=[ppl[fam,'D'+training+k] for k in ('N','M')]
  ya=243+(250-a)*3.53
  yb=243+(250-b)*3.53
  line(left+124,ya,left+404,yb,c,3)
  dot(left+124,ya,5,c);dot(left+404,yb,5,c)
  text(left+108,ya+7,f'{a:.2f}',21,c,1,'end')
  text(left+419,yb+(16 if training=='N' else -4),f'{b:.2f}',20,c,1)
text(29,471,'How much of the ordinary gradient remains?',26,ink,1)
text(1110,471,'Mean per token at update 216',18,gray,0,'end')
for j,(subset,label,c) in enumerate([('miss','No vote for the target',blue),('hit','At least one correct vote',teal),('low','Correct vote and reader assigns under 1%',rust)]):
 y=507+38*j
 value=weights[subset]
 text(30,y+6,label,18,ink)
 rect(429,y-9,585,18,pale);rect(429,y-9,value*585,18,c)
 text(1109,y+6,f'{value:.1%}',20,c,1,'end')
line(29,610,1110,610,grid,1)
text(30,640,'First 16 training batches per start. The bottom row is a subset of correct votes. Evaluation sources were previously studied.',17,gray)
(base/'results.svg').write_text('\n'.join(o+['</svg>']))
