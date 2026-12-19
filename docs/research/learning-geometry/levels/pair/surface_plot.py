"""Render the change in an absolute-value query over training from aggregate CSVs."""
from pathlib import Path
from html import escape
import csv,math,statistics as st
def read(file):return list(csv.DictReader(open(file)))
P={(int(r['step']),round(10*float(r['A'])),round(10*float(r['B']))):float(r['probability']) for r in read('surface.csv')}
G=read('geometry.csv');L=read('paths.csv')
def mean(grid,step,arm,measure):
 rows=[r for r in grid if r['regime']=='skew' and int(r['step'])==step and r['arm']==arm and r.get('shift','reversed')=='reversed']
 assert len(rows)==6
 return st.mean(float(r[measure])/(float(r['power']) if measure=='S' else 1) if measure!='S' else float(r['S'])**2/float(r['power']) for r in rows)
w=1150;h=934
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc"><title id="title">How a learned query switches from a shortcut to a two-cue rule</title><desc id="desc">Four decision surfaces, a decomposition of the query margin on every sign combination and a comparison against a linear reader.</desc>']
ink='#112f48';muted='#435b70';teal='#006e6d';orange='#b24623';grid='#d0dee4'
def rect(x,y,width,height,color):svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')
def line(x,y,z,t,c=grid,size=1):svg.append(f'<line x1="{x}" y1="{y}" x2="{z}" y2="{t}" stroke="{c}" stroke-width="{size}"/>')
def text(x,y,s,size=18,c=ink,bold=0,anchor='start'):
 svg.append(f'<text x="{x}" y="{y}" fill="{c}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>')
def point(x,y,s,c):svg.append(f'<circle cx="{x}" cy="{y}" r="{s}" fill="{c}"/>')
def rgb(p):
 near=[248,247,240];far=[0,96,100] if p>=.5 else [176,65,25]
 return '#'+''.join('%02x'%round(a+abs(2*p-1)*(b-a)) for a,b in zip(near,far))
rect(0,0,w,h,'#ffffff')
text(41,38,'KAM    /    WHAT THE QUERY LEARNED',16,teal,1)
text(1105,38,'PAIRED SYNTHETIC TASK',16,muted,1,'end')
text(40,86,'From a shortcut to a two-cue decision',40,ink,1)
text(42,123,'The shortcut always says “+”. The correct address is + when A and B agree, and − when they differ.',21,muted)
for k,step in enumerate((0,16,32,128)):
 x=80+275*k;y=195
 text(x+105,174,('Before training' if step==0 else f'Update {step}'),21,ink,1,'middle')
 for i in range(21):
  for j in range(21):
   p=P[step,i-10,10-j]
   rect(x+i*10,y+j*10,10.2,10.2,rgb(p))
 line(x+105,y,x+105,y+210,'#a5b0ae');line(x,y+105,x+210,y+105,'#a5b0ae')
 for a in (-1,1):
  for b in (-1,1):
   v=P[step,a*10,b*10]
   xx=x+105+86*a;yy=y+105-86*b
   point(xx,yy,15,'#fff');text(xx,yy+6,'+' if a==b else '−',20,ink,1,'middle')
 text(x+5,432,'−1',16,muted,0,'middle');text(x+205,432,'+1',16,muted,0,'middle')
 text(x+105,432,'A',17,muted,1,'middle')
 if k==0:
  text(69,209,'+1',16,muted,0,'end');text(69,404,'−1',16,muted,0,'end');text(51,306,'B',17,muted,1)
text(43,476,'Model probability of address +',19,ink,1)
for i in range(101):rect(348+3*i,459,3.2,18,rgb(i/100))
for i,v in enumerate(['0','½','1']):text(348+150*i,500,v,16,muted,0,'middle')
text(686,474,'White markers give the correct corner labels.',19,muted)
text(42,532,'Only the four corners are data. Interiors show how the fitted function extends between them.',19,muted)
line(42,554,1106,554)
stages=(0,1,4,16,32,64,128)
for j in range(2):
 x=95+550*j
 text(x-50,595,['Share of squared assignment margin','Address accuracy after shortcut reversal'][j],22,ink,1)
 for i,lab in enumerate([('Product A × B','Shortcut'),('Spline','Linear')][j]):
  u=x+205*i;line(u,627,u+24,627,[teal,orange][i],4);text(u+35,633,lab,18,[teal,orange][i],1)
 for r in (0,.5,1):
  y=818-155*r;line(x,y,x+426,y);text(x-12,y+5,f'{100*r:.0f}%',16,muted,0,'end')
 for ix,a in enumerate(stages):text(x+71*ix,845,str(a),16,muted,0,'middle')
 for i,c in enumerate((teal,orange)):
  prev=None
  for ix,a in enumerate(stages):
   if j:xval=mean(L,a,('SO','DO')[i],'key')
   else:xval=mean(G,a,'SO',('AB_fraction','S')[i])
   xx=x+71*ix;yy=818-155*xval
   if prev:line(*prev,xx,yy,c,3.4)
   point(xx,yy,4.6,c);prev=(xx,yy)
 text(x+213,873,'Training update',16,muted,0,'middle')
text(42,913,'Six starts. All 256 sign patterns for the margin analysis. Unscaled readout on 192 held sources for accuracy.',18,muted)
svg.append('</svg>')
Path('surface.svg').write_text('\n'.join(svg)+'\n')
