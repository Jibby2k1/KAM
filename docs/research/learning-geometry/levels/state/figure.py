"""Standalone figure and evidence table from the adjacent six-start trajectories."""
from pathlib import Path
from html import escape
from xml.etree import ElementTree as ET
import csv
root=Path(__file__).resolve().parent
with (root/'trajectories.csv').open(newline='') as f:
    d={(float(r['t']),float(r['rho']),r['model'],r['setting'],int(r['step'])):r for r in csv.DictReader(f)}
assert len(d)==1320
def get(r,m='affine',k='gain',tag='cue',s=512,t=.8):
    return float(d[t,r,m,tag,s][k])
rho=[0,.25,.5,.75,1]
steps=[0]+[2**i for i in range(10)]
names=['affine','mlp','product']
words=['Affine','MLP','Product']
data=[]
for r in rho:
    row=dict(rho=r,state_optimum=get(r,k='oracle',tag='state'),cue_optimum=get(r,k='oracle'),
             conditional_information=get(r,k='information'),affine_excess_reduced=get(r,k='approximation'))
    for m in names:
        for tag in ('cue','product','sham'):
            row[f'{m}_{tag}_gain']=get(r,m,tag=tag)
        row[f'{m}_cue_mask_cost']=get(r,m,'removal_cost')
        row[f'{m}_cue_mixture_risk']=get(r,m,'mixture')
        row[f'{m}_null_cue_gain']=get(r,m,t=.5)
    assert abs(row['conditional_information']+row['affine_excess_reduced']-row['affine_cue_gain'])<1e-12
    data.append(row)
with (root/'evidence.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]))
    w.writeheader()
    w.writerows(data)
ink='#162f43'; muted='#425f70'; grid='#d5e1e7'; paper='#ffffff'; ice='#eff5f7'
teal='#006d66'; rust='#b24924'; blue='#4855ac'; colors=[rust,blue,teal]
W,H=1150,1120
out=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
'<title id="title">The same gain can tell two different stories</title>',
'<desc id="desc">The affine reader gains 0.193 nats from a cue in five synthetic populations. As the state goes from independent to fully informative about the cue, conditional information falls to zero. A nonlinear reader can learn the interaction. Masking a redundant cue can still hurt.</desc>']
def rect(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,s,size=21,c=ink,b=False,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{escape(s)}</text>')
def line(x,y,u,v,c,w=2):
    out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,size=5):
    out.append(f'<circle cx="{x}" cy="{y}" r="{size}" fill="{c}"/>')
rect(0,0,W,H,paper)
txt(46,43,'LEARNING THE GEOMETRY OF RETRIEVAL     /     A CONTROLLED EXAMPLE',16,teal,True)
txt(44,98,'The same gain can tell two different stories',45,ink,True)
txt(46,145,'An older bit predicts the next sign 80% of the time. A reader sees two signs, A and B.',23)
txt(46,179,'We vary how well their product reveals the older bit, then give the reader that bit directly.',23)
rect(30,209,1090,362,ice)
txt(54,250,'Where does the affine reader’s 0.193-nat gain come from?',27,ink,True)
for x,c,label in [(55,teal,'New information given the state'),(498,rust,'Information the reader could not extract')]:
    rect(x,275,17,17,c)
    txt(x+27,291,label,20,ink,True)
txt(55,335,'State correlation',18,muted,True)
txt(780,335,'New',18,teal,True,'end')
txt(938,335,'Recovered',18,rust,True,'end')
txt(1085,335,'Total gain',18,ink,True,'end')
for i,r in enumerate(rho):
    y=366+42*i
    v=get(r,k='information')
    a=get(r,k='approximation')
    txt(55,y+5,f'ρ = {r:.2f}',21,ink,True)
    w=473*v/(a+v)
    rect(224,y-15,473,23,rust)
    if w>0:rect(224,y-15,w,23,teal)
    for x,c,num in [(780,teal,v),(938,rust,a),(1085,ink,a+v)]:
        txt(x,y+5,f'{max(0,num):.3f}',21,c,True,'end')
txt(46,619,'At full correlation, the cue equals A × B',30,ink,True)
txt(47,662,'Learning without the cue',23,ink,True)
txt(47,693,'Extra log loss above the optimum, in nats',18,muted)
txt(610,662,'Masking after training with the cue',23,ink,True)
txt(610,693,'Additional loss at fixed weights, in nats',18,muted)
for i,label in enumerate(words):
    x=(95,231,355)[i]
    dot(x,729,colors[i],7)
    txt(x+14,735,label,19,colors[i],True)
def height(v):return 920-790*max(v,0)
for v in (0,.1,.2):
    y=height(v)
    line(100,y,528,y,grid,2)
    txt(86,y+6,f'{v:.1f}',17,muted,False,'end')
for i,m in enumerate(names):
    pts=[]
    for k,s in enumerate(steps):
        x=100+42*k
        y=height(get(1,m,'excess','state',s))
        if i==0 and k%2==0:txt(x,949,str(s),16,muted,False,'middle')
        if k:line(*pts[-1],x,y,colors[i],3)
        dot(x,y,colors[i],4)
        pts.append((x,y))
txt(310,978,'Adam updates, doubling after step 1',17,muted,False,'middle')
for i,m in enumerate(names):
    y=751+i*65
    v=get(1,m,'removal_cost')
    txt(609,y+6,words[i],20,colors[i],True)
    rect(712,y-16,v*1500,27,colors[i])
    txt(1080,y+5,f'{v:.3f}',21,ink,True,'end')
txt(609,934,'All three readers fit the cue equally well.',19,ink,True)
txt(609,965,'Zero is outside the cue’s training support.',18,muted)
rect(0,1006,W,114,ink)
txt(46,1049,'At ρ = 1, the MLP trained without the cue reaches the same loss. Masking it still hurts.',22,paper,True)
txt(46,1086,'Exact synthetic population  /  Six starts averaged  /  512 full-batch updates  /  Linear fits repeat  /  Values rounded',18,'#d4e5ef')
out.append('</svg>')
ET.fromstring(''.join(out))
(root/'state.svg').write_text('\n'.join(out)+'\n',encoding='utf8')
