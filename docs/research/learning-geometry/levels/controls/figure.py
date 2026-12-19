"""Standard library. Reads summary.csv and geometry.csv alongside this script."""
from pathlib import Path
from html import escape
import csv
root=Path(__file__).resolve().parent
def table(name):
 with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
D={(z['version'],z['regime'],z['shift'],z['arm']):z for z in table('summary')}
G=table('geometry')
models=['DO','SO','RO','BO']
labels=['Linear dot','Spline','ReLU','Bilinear dot']
colors=['#526577','#00685e','#5548ac','#ae481c']
ink='#152f42';muted='#455f72';paper='#ffffff';ice='#edf4f7';grid='#cedbe2'
W,H=1150,1250
out=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
'<title id="title">Different paths to the same retrieval rule</title>',
'<desc id="desc">A spline and a ReLU reader recover all keys under rotation and unseen noise patterns. With a strong training shortcut, ReLU learns the product later. The learned bilinear reader develops the product early but misses some keys.</desc>']
def rect(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,s,size=21,c=ink,b=False,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{escape(s)}</text>')
def line(x,y,u,v,c,w=2):
    out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,size=5):
    out.append(f'<circle cx="{x}" cy="{y}" r="{size}" fill="{c}"/>')
rect(0,0,W,H,paper)
txt(46,44,'LEARNING THE GEOMETRY OF RETRIEVAL    /    TWO SIMULTANEOUS REQUESTS',16,colors[1],True)
txt(44,99,'Different paths to the same retrieval rule',46,ink,True)
txt(46,148,'The correct address is the product of two signs. A tempting shortcut agrees 87.5% of the time',22)
txt(46,180,'during skewed training. How quickly does the true product shape each reader’s decisions?',22)
rect(30,211,1090,402,ice)
txt(54,251,'Share of the decision margin’s squared magnitude explained by the product',24,ink,True)
for j,x in enumerate([115,365,561,797]):
 dot(x,288,colors[j],7)
 txt(x+16,295,labels[j],20,colors[j],True)
steps=[0,1,4,16,32,64,128]
for i,v in enumerate(['visible','rotated']):
 x=110+i*535
 txt(x+205,343,'Original axes' if not i else 'Rotated axes',22,ink,True,'middle')
 for y in [0,.5,1]:
  cy=540-165*y
  line(x,cy,x+408,cy,grid)
  txt(x-12,cy+5,f'{y:.0%}',16,muted,False,'end')
 for j,m in enumerate(models):
  for k,t in enumerate(steps):
   a=[float(z['AB_fraction']) for z in G if z['version']==v and z['arm']==m and z['regime']=='skew' and int(z['step'])==t]
   assert len(a)==6
   xx=x+68*k
   yy=540-165*sum(a)/6
   if k:line(px,py,xx,yy,colors[j],3)
   dot(xx,yy,colors[j],5)
   if j==0:txt(xx,565,str(t),16,muted,False,'middle')
   px,py=xx,yy
 txt(x+204,594,'Training updates at saved checkpoints',17,muted,False,'middle')
txt(46,662,'On eight unseen noise patterns, both hinges recover every key',29,ink,True)
txt(46,701,'Expected log loss per output in nats (lower is better)   /   Correct addresses (higher is better)',21,muted)
for x,label in zip((46,163,258),('Axes','Fit','Test')):
 txt(x,749,label,19,muted,True)
for j,m in enumerate(models):txt(453+184*j,749,labels[j],20,colors[j],True,'middle')
line(44,763,1105,763,grid)
i=0
for v in ['visible','rotated']:
 for r in ['skew','even']:
  for s in ['neutral','reversed']:
   y=793+39*i
   if i%2==0:rect(35,y-24,1078,36,ice)
   if i%4==0:txt(46,y,v.title(),19,ink,True)
   if i%2==0:txt(163,y,r.title(),19,ink,True)
   txt(258,y,s.title(),18,muted)
   for j,m in enumerate(models):
    a=D[v,r,s,m]
    txt(453+184*j,y,f"{float(a['nll']):.4f} / {float(a['key']):.1%}",18,colors[j],True,'middle')
   i+=1
txt(46,1111,'The exact product rule achieves 0.5004 nats and 100% key recovery. Uniform votes give 0.6931 nats.',20)
txt(46,1145,'Shortcut agreement in the generator is 50% for even or neutral cases and 12.5% for reversed tests.',19,muted)
rect(0,1177,W,73,ink)
txt(46,1220,'Synthetic paired retrieval   /   192 held sources   /   Six starts averaged   /   Ordinary likelihood   /   88 slots each',19,paper,True)
(root/'controls.svg').write_text('\n'.join(out+['</svg>'])+'\n')
