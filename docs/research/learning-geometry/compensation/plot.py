"""Rebuild paired gradient controls from saved aggregate tables."""
from pathlib import Path
import csv,html
base=Path(__file__).resolve().parent
with (base/'training/decisions.csv').open() as f:
 data={(r['family'],r['arm'],r['reference']):[float(r[n])*1000 for n in ['gain','low','high']] for r in csv.DictReader(f)}
o=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="658" viewBox="0 0 1140 658" role="img"><title>Where the learning signal goes</title><desc>Paired standalone predictions on Web and technical text. Positive values mean lower loss for the intervention than its reference. Error bars are simultaneous bootstrap intervals.</desc>']
ink='#122d43';teal='#007164';gray='#4b6376';rust='#ae461c';blue='#3159a1';pale='#f1f5f8'; grid='#d3dfe6'
def rect(x,y,w,h,c):o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def text(x,y,t,s=18,c=ink,b=0,a='start'):o.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{html.escape(t)}</text>')
def line(x,y,u,v,c,w=2):o.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,r,c):o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
rect(0,0,1140,658,'#ffffff')
text(28,35,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,1)
text(1110,35,'MEMORY OFF AT TEST    /    SIX PAIRED STARTS',15,gray,1,'end')
text(28,88,'Which tokens receive the learning signal?',39,ink,1)
text(29,124,'Bits saved per 1,000 bytes at update 216. Above zero means better standalone predictions.',20,gray)
dot(43,162,6,teal);text(60,168,'Dot attention',18,teal,1)
rect(241,156,12,12,rust);text(265,168,'Projected hinge',18,rust,1)
text(1109,168,'Whiskers show adjusted 95% intervals',18,gray,0,'end')
rows=[('UN','MN','Uniform weight','vs mixed training'),('BN','MN','Reassigned weights','vs mixed training'),('HN','MN','Half ordinary loss','vs mixed training'),('HN','NN','Half ordinary loss','vs ordinary training')]
for i,(_,_,label,ref) in enumerate(rows):
 y=266+77*i
 if not i%2:rect(25,y-33,1090,69,pale)
 text(38,y-3,label,18,ink,1)
 text(38,y+21,ref,17,gray)
for ix,label in enumerate(['Web','Technical']):
 a=289+ix*424
 def X(x):return a+(x+15)*7.38
 text(a+173,210,['Web  ·  128 hosts','Technical writing  ·  4 sites'][ix],22,ink,1,'middle')
 for x in [-15,-10,-5,0,5,10,15,20,25,30]:
  line(X(x),228,X(x),531,gray if x==0 else grid,2 if x==0 else 1)
  text(X(x),555,str(x).replace('-','−'),15,gray,0,'middle')
 for j,k in enumerate('DP'):
  c=teal if j==0 else rust
  for i,(u,v,_,_) in enumerate(rows):
   y=254+77*i+25*j
   m,l,h=data[label,k+u,k+v]
   assert -15<=l<=m<=h<=30
   line(X(l),y,X(h),y,c,3)
   for bound in (l,h):line(X(bound),y-4,X(bound),y+4,c,2)
   if j==0:dot(X(m),y,6,c)
   else:rect(X(m)-5,y-5,10,10,c)
   text(a+391,y+6,('%+.1f'%m).replace('-','−'),17,c,1,'end')
line(29,580,1110,580,grid,1)
text(29,610,'The first three rows compare against training with a 15% memory share. The last compares against training without it.',17,ink)
text(29,637,'Web intervals resample hosts. Technical intervals resample publication days within each site. Both sources were previously studied.',16,gray)
(base/'results.svg').write_text('\n'.join(o+['</svg>']))
