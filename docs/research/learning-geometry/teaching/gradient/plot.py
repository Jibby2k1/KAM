"""Render a one-step, local experiment from the published aggregate tables."""
from pathlib import Path
import csv,sys,math
from html import escape
def select(path,**keys):
 with open(path,encoding='utf8') as f:
  rows=[r for r in csv.DictReader(f) if all(r[k]==v for k,v in keys.items())]
 if len(rows)!=1:raise ValueError((path,keys))
 return rows[0]
if len(sys.argv)!=4:raise SystemExit('python3 plot.py means.csv contrasts.csv gradient.svg')
_,means,contrasts,out=sys.argv
def arm(a):return select(means,kind='D',step='216',arm=a)
base,aux=arm('bare'),arm('hit')
delta=select(contrasts,kind='D',step='216',ref='bare')
q0,q1=[float(aux[k]) for k in ('identity','probe')]
net,lo,hi=[float(delta[k])*1e6 for k in ('delta','lower','upper')]
c=1/math.sqrt(1.01)
loss=50000*(c-1)*float(base['alignment'])
side=50000*(float(aux['alignment'])-c*float(base['alignment']))
remainder=net-loss-side
def same(x,y):
 if abs(x-y)>1e-9:raise ValueError((x,y))
same(net,1e6*(float(aux['gain'])-float(base['gain'])))
same(loss+side,50000*float(delta['delta_gradient']))
if not (0<q1<q0<.50 and -35<lo<net<0<hi<10 and delta['passes']=='0' and side>0 and remainder<0):raise ValueError('Review layout for changed results')
navy='#132D45';slate='#465D70';teal='#006D64';brick='#AB421A';muted='#D4E1E9';wash='#EDF4F7'
buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="762" viewBox="0 0 1080 762" role="img" aria-labelledby="title description">','<title id="title">A useful predictor can still give a weak training signal</title>',
 f'<desc id="description">At update 216 the state improved hit forecast loss from {q0:.5f} to {q1:.5f}. Relative to ordinary training, rotating the update saved {net:.2f} micro-nats per byte with adjusted interval {lo:.2f} to {hi:.2f}. The sign remains uncertain.</desc>',
 '<rect width="1080" height="762" fill="white"/><g font-family="Arial, Helvetica, sans-serif">']
def text(x,y,txt,size=17,color=navy,heavy=False,align='start'):
 buf.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{700 if heavy else 400}" font-size="{size}" fill="{color}">{escape(txt)}</text>')
def rect(x,y,w,h,color):
 buf.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')
def line(x,y,a,b,color=muted,w=1):
 buf.append(f'<line x1="{x:.3f}" y1="{y:.3f}" x2="{a:.3f}" y2="{b:.3f}" stroke="{color}" stroke-width="{w}"/>')
def arrow(x,y,n,d,color):
 buf.append(f'<path transform="translate({x} {y}) rotate({d:.6f})" d="M0,-2 H{n-15} V-7 L{n},0 L{n-15},7 V2 H0Z" fill="{color}"/>')
def signed(x):return f'{x:+.2f}'.replace('-','−')
text(32,30,'KAM / LEARNING THE GEOMETRY OF RETRIEVAL',14,teal,True)
text(1048,30,'DOT ATTENTION    /    UPDATE 216    /    SIX STARTS',14,slate,True,'end')
text(32,79,'A useful predictor can still give a weak training signal',37,navy,True)
text(32,112,'A hit means the correct next token was among the three suggestions from memory.',20,slate)
line(32,136,1048,136)
text(32,172,'1   Can we predict a hit?',23,navy,True)
text(32,203,'Log loss per eligible prediction in nats. Lower is better.',17,slate)
for y,name,v,col in [(238,'Lookup ID',q0,slate),(281,'ID + state',q1,teal)]:
 text(32,y+6,name,17,col,True);rect(153,y-10,304*v/.50,20,col);text(508,y+6,f'{v:.5f}',18,col,True,'end')
line(153,219,153,300,slate)
text(32,334,f'The hidden state cut hit loss by {100*(1-q1/q0):.1f}%.',19,teal,True)
line(537,156,537,345)
text(568,172,'2   Does it help the next token?',23,navy,True)
text(568,203,'Turn the usual step slightly toward the hit objective.',17,slate)
arrow(590,281,326,0,navy)
arrow(590,281,326,-math.degrees(math.atan(.1)),teal)
text(935,254,'Rotated',17,teal,True);text(935,287,'Ordinary',17,navy,True)
text(610,234,'Both steps have length 0.05.',16,slate)
text(568,318,'A 5.71° turn keeps the length fixed and gives up',17,slate)
text(568,340,'a small fraction of the ordinary direction.',17,slate)
rect(32,370,1016,44,wash)
text(47,399,'3   What changed in the language model?',21,navy,True)
text(1032,399,'Micro-nats saved per byte. Positive favors rotation.',17,slate,False,'end')
x=lambda v: 335+(35+v)*12.2
for z in [-30,-20,-10,0,10]:
 line(x(z),452,x(z),641,slate if z==0 else muted,1.5 if z==0 else 1)
 text(x(z),442,'0' if z==0 else f'{z:+d}'.replace('-','−'),15,slate,False,'middle')
for y,name,v in [(471,'Extra direction',side),(512,'Less ordinary direction',loss),(553,'Remaining finite-step effect',remainder)]:
 col=teal if v>0 else brick
 text(42,y+6,name,18)
 rect(min(x(v),x(0)),y-10,abs(x(v)-x(0)),20,col)
 text(1016,y+6,signed(v),20,col,True,'end')
line(32,579,1048,579)
text(42,612,'Net change vs ordinary',19,navy,True)
line(x(lo),606,x(hi),606,navy,3)
for z in (lo,hi):line(x(z),598,x(z),614,navy,2)
buf.append(f'<circle cx="{x(net):.3f}" cy="606" r="8" fill="{navy}" stroke="white" stroke-width="2"/>')
text(1016,612,signed(net),21,navy,True,'end')
text(42,659,f'Adjusted 95% interval  [{signed(lo)}, {signed(hi)}].   The data do not resolve whether the turn helps or hurts.',19,navy,True)
line(32,677,1048,677)
text(32,707,'The first two bars show the gradient prediction. The third accounts for the difference after taking the actual step.',17,slate)
text(32,733,'Paired resampling on 192 training hosts, adjusted across 12 tests. This measures one step on previously seen data.',17,slate)
buf.append('</g></svg>')
Path(out).write_text('\n'.join(buf)+'\n',encoding='utf8')
