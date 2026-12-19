"""Draw all-target effects and paired training contrasts. Standard library only."""
from pathlib import Path
import csv,html,math
lab=Path(__file__).resolve().parent
def load(file):
 with (lab/file).open() as f:return list(csv.DictReader(f))
rows=load('decomposition.csv')
sites=['Web','Technical']
items={(r['site'],r['kind']):r for r in rows if r['step']=='216' and r['site'] in sites}
tests=load('contrast.csv')
ink='#162f45';slate='#4c6477';teal='#007e79';rust='#ad4228';gray='#e3ebee';navy='#34548d';gold='#976615'
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 914" width="1080" height="914" role="img" aria-labelledby="title desc"><title id="title">Does training with memory add anything?</title><desc id="desc">Bars show savings compared to no memory. Intervals below isolate the effect of training with it.</desc>']
def box(x,y,w,h,c,r=0):svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def line(x,y,a,b,c=gray,w=1):svg.append(f'<path d="M {x} {y} L {a} {b}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c):svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{c}"/>')
def text(x,y,s,sz=18,c=ink,bold=False,anchor='start'):
 svg.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{sz}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{c}">{html.escape(str(s))}</text>')
def value(a):
 return f'{float(a)*1000:+.2f}'.replace('-','−')
box(0,0,1080,914,'#fff')
text(40,42,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',16,teal,True)
text(40,89,'Does training with memory add anything?',38,ink,True)
text(40,125,'Savings in thousandths of a bit per byte. Positive means better prediction. All positions count.',21,slate)
text(40,177,'1    Compare each reader to its own baseline without memory',24,ink,True)
for i,(title,col) in enumerate([('Add votes at test',navy),('Train and test with votes',teal),('Train with votes, then remove',rust)]):
 x=[44,325,655][i];box(x,205,16,16,col,3);text(x+24,220,title,19)
fields=['read_only','joint','removed']
v=[1000*float(q[k]) for q in items.values() for k in fields]
lo,hi=min(-.5,min(v)),max(.5,max(v))
span=hi-lo
for i,site in enumerate(sites):
 x=40+512*i
 box(x,243,486,283,'#f5f8fa',10)
 text(x+18,277,['Web','Four technical sites'][i],22,ink,True)
 def coord(a):return x+125+268*(a-lo)/span
 xx=coord(0)
 for j,k in enumerate('DP'):
  y=312+j*104
  text(x+16,y+34,['Dot','Hinge'][j],20,ink,True)
  for l,(f,color) in enumerate(zip(fields,[navy,teal,rust])):
   a=1000*float(items[site,k][f]);z=coord(a);u=y+l*28
   box(min(z,xx),u-9,max(abs(z-xx),.7),18,color,3)
   text(x+469,u+6,value(a/1000),18,color,True,'end')
 line(xx,294,xx,491,slate,1)
 text(xx,516,'0',16,slate,False,'middle')
text(40,575,'2    Give both readers the same votes at test',24,ink,True)
text(40,609,'Only training changes. Dots show six-start means. Lines show adjusted source intervals.',20,slate)
chosen=[r for r in tests if r['reference'][1:]=='NW']
assert len(chosen)==4
limit=max(abs(float(r[t])*1000) for t in ('lower','upper') for r in chosen)
limit=math.ceil(max(limit,1)*10)/10
def scale(val):return 586+220*val/limit
for ix in (-1,0,1):
 x=scale(ix*limit);line(x,647,x,801,slate if ix==0 else gray)
 text(x,638,str(round(ix*limit,2)).replace('-','−'),16,slate,False,'middle')
for i,r in enumerate(chosen):
 y=669+37*i
 m,l,h=(1000*float(r[s]) for s in ('saving','lower','upper'))
 c=teal if l>0 else rust if h<0 else slate
 text(47,y+6,('Web' if r['family']=='Web' else 'Technical')+'   /   '+('dot' if r['trial'][0]=='D' else 'hinge'),19,ink,True)
 line(scale(l),y,scale(h),y,c,4);dot(scale(m),y,c)
 text(1036,y+6,f'{value(m/1000)}  [{value(l/1000)}, {value(h/1000)}]',17,c,True,'end')
line(40,826,1040,826)
text(40,859,'67,927 tokens from previously examined texts. Technical sites receive equal weight.',19,slate)
text(40,889,'Bootstrap by Web host or publication day within site. Fixed memory bank and six paired starts.',18,slate)
svg.append('</svg>')
(lab/'effects.svg').write_text('\n'.join(svg)+'\n')
