"""Plot from the aggregate CSVs using the standard library."""
from pathlib import Path
from html import escape
import csv, math
root=Path(__file__).resolve().parent
def read(name):
 with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
d={(r['arm'],int(r['step'])):r for r in read('curve')}
m={(r['contrast'],int(r['step'])):r for r in read('contrasts')}
steps=sorted({k[1] for k in d})
ink='#142f43';muted='#456075';paper='#ffffff';ice='#f0f5f8';grid='#d4dfe7'
teal='#00665d';purple='#5041a2';rust='#ac4218';slate='#455b78'
colors={'S':teal,'M':slate,'H':rust,'R':purple}
names={'S':'Spline','M':'Full + linear','H':'Half only','R':'ReLU'}
W,H=1140,1160
out=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
'<title id="title">Which part of the hinge delays learning?</title>',
'<desc id="desc">Four readers differ only in the coefficient of the absolute value and the linear term in a learned branch. The top plot reports key recovery and the bottom plot shows paired contrasts on a reversed population at update 32.</desc>']
def rect(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,s,size=21,c=ink,b=False,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{escape(s)}</text>')
def line(x,y,u,v,c,w=2):
    out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,size=5):
    out.append(f'<circle cx="{x}" cy="{y}" r="{size}" fill="{c}"/>')
rect(0,0,W,H,paper)
txt(42,44,'LEARNING THE GEOMETRY OF RETRIEVAL    /    CONTROLLED LEARNING DYNAMICS',16,teal,True)
txt(40,99,'Which part of the hinge delays learning?',46,ink,True)
txt(42,147,'Each reader keeps a free linear term. We vary two features of its second branch independently.',21)
txt(42,181,'The absolute value gets full or half strength. A second linear term is either absent or added.',21)
rect(27,209,1086,415,ice)
txt(52,249,'Correct addresses when the shortcut reverses',25,ink,True)
for x,a,label in zip([91,327,605,844],'SMHR',['|z|','|z| + 0.5z','0.5|z|','0.5|z| + 0.5z']):
 dot(x,288,colors[a],7)
 txt(x+15,295,names[a],20,colors[a],True)
 txt(x+15,323,label,19,muted)
def xx(t):return 117+93*steps.index(t)
def yy(v):return 562-205*v
for v in [0,.25,.5,.75,1]:
 y=yy(v)
 line(117,y,1047,y,grid)
 txt(103,y+6,f'{v:.0%}',17,muted,False,'end')
for t in steps:
 txt(xx(t),588,str(t),17,ink if t==32 else muted,t==32,'middle')
txt(570,612,'Saved updates, spaced equally for display',16,muted,False,'middle')
line(xx(32),347,xx(32),562,'#9daebe',2)
for a in 'MHSR':
 for i,t in enumerate(steps):
  x=xx(t);y=yy(float(d[a,t]['key']))
  if i:line(px,py,x,y,colors[a],3)
  dot(x,y,colors[a],5)
  px,py=x,y
txt(43,676,'The step-32 gap is mostly due to the strength of the absolute value',28,ink,True)
txt(43,714,'Paired changes in correct addresses, in percentage points. Intervals account for 18 comparisons.',21,muted)
def sx(v):return 475+520*v
for n in [0,.2,.4,.6]:
 line(sx(n),750,sx(n),975,grid,2)
 txt(sx(n),747,f'{n*100:.0f}',16,muted,False,'middle')
for j,(label,name,col) in enumerate([('Spline minus ReLU','S-R',ink),('Restore full absolute value','L',teal),('Remove extra linear term','Z',purple),('Interaction of the changes','interaction',slate)]):
 v,lo,hi=[float(m[name,32][f]) for f in ['estimate','lower','upper']]
 y=783+54*j
 txt(46,y+7,label,20,col,True)
 line(sx(lo),y,sx(hi),y,col,4)
 for n in [lo,hi]:line(sx(n),y-7,sx(n),y+7,col,2)
 dot(sx(v),y,col,7)
 txt(1090,y+7,f'{100*v:+.1f}   [{100*lo:+.1f}, {100*hi:+.1f}]',20,col,True,'end')
rect(28,998,1084,84,ice)
txt(49,1031,'At update 128, mean recovery exceeds 99.7% for all four readers.',24,ink,True)
txt(49,1064,'The early gap closes. ReLU finishes 0.29 percentage points ahead of the spline.',21,muted)
rect(0,1104,W,56,ink)
txt(42,1139,'24 independent training panels and rotations    /    Six paired starts each    /    All 256 sign patterns tested',19,paper,True)
(root/'dynamics.svg').write_text('\n'.join(out+['</svg>'])+'\n')
