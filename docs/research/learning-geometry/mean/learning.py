"""Run python3 learning.py with traces.csv and trajectories.csv alongside it. Standard library only."""
from pathlib import Path
from html import escape
import csv
from xml.etree import ElementTree as ET
root=Path(__file__).resolve().parent
def data(name):
    with (root/name).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
train={(r['objective'],int(r['step'])):r for r in data('traces.csv') if r['role']=='fixed'}
test={(r['site'],r['arm']):r for r in data('trajectories.csv') if r['mode']=='centered'}
arms=['alignment','log','narrow']
labels=['Query alignment','Log likelihood','Narrow entropy']
colors=['#00766c','#3d51a8','#af491e']
steps=[0,1,8,16,32]
assert len(train)==99
def series(arm,field):
    if field in ['Web','Technical']:
        return [(s,1000*float(test[field,'initial' if s==0 else 'fixed_'+arm+str(s)]['bpb_saved'])) for s in steps]
    return [(s,1000*float(train[arm,s][field])) for s in range(33)]
for f in ('alignment','reference','log','Web','Technical'):
    assert len({series(a,f)[0][1] for a in arms})==1
ink='#132e43';muted='#445f73';grid='#d9e3e9';paper='#ffffff';ice='#f1f6fa';soft='#e5f4f0'
W,H=1180,1328
out=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
'<title id="title">What did the memory learn to favor?</title>',
'<desc id="desc">All three fixed-role training objectives improved query alignment. Narrow entropy also increased reference alignment. On Web and four technical sites the centered edits ended slightly worse than the unchanged reader. The chart uses separate units for training and external forecasts.</desc>']
def rect(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,s,size=21,c=ink,b=False,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{escape(s)}</text>')
def line(x,y,u,v,c,w=2):
    out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def stroke(pts,k):
    # Dash by arc length, retaining the same geometry in every renderer.
    cycle=[(99999,0),(10,7),(4,5)][k]
    offset=0
    for (x,y),(u,v) in zip(pts,pts[1:]):
        length=((x-u)**2+(y-v)**2)**.5
        z=0
        while z<length-1e-8:
            phase=offset%sum(cycle)
            if phase<1e-8 or sum(cycle)-phase<1e-8:phase=0
            if abs(phase-cycle[0])<1e-8:phase=cycle[0]
            on=phase<cycle[0]
            advance=min(length-z,(cycle[0] if on else sum(cycle))-phase)
            if on:
                a,b=z/length,(z+advance)/length
                line(x+(u-x)*a,y+(v-y)*a,x+(u-x)*b,y+(v-y)*b,colors[k],5 if k==0 else 3.4)
            offset+=advance;z+=advance
def mark(x,y,k):
    if k==0:rect(x-5,y-5,10,10,colors[k])
    else:out.append(f'<circle cx="{x}" cy="{y}" r="{3.7 if k==1 else 4.5}" fill="{colors[k]}"/>')
def panel(x,y,title,field,low,high,ticks):
    txt(x,y,title,23,ink,True)
    X=lambda t:x+72+441*t/32
    Y=lambda t:y+33+164*(high-t)/(high-low)
    for u in ticks:
        label=f'{u:.2f}' if high==0 and u else str(u)
        txt(x+59,Y(u)+6,label.replace('-','−'),17,muted,False,'end')
        line(X(0),Y(u),X(32),Y(u),grid if u else '#8399ab',1 if u else 2)
    for step in [0,8,16,24,32]:
        txt(X(step),y+223,str(step),17,muted,False,'middle')
    txt(x+286,y+248,'Training updates',16,muted,False,'middle')
    for k,a in enumerate(arms):
        path=series(a,field)
        assert all(low<=v<=high for _,v in path)
        stroke([(X(t),Y(v)) for t,v in path],k)
        for t,v in path:
            if t in steps:mark(X(t),Y(v),k)
rect(0,0,W,H,paper)
txt(50,44,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',17,muted,True)
txt(1130,44,'FIXED ROLES     •     SIX STARTS',17,muted,True,'end')
line(50,62,1130,62,grid)
txt(50,115,'What did the memory learn to favor?',44,ink,True)
txt(50,157,'All three objectives improved the fit to training queries. Narrow entropy also favored the reference.',22)
for k,x in enumerate([55,434,817]):
    stroke([(x,199),(x+64,199)],k);mark(x+32,199,k)
    txt(x+79,206,labels[k],21,colors[k],True)
rect(33,234,1114,384,ice)
txt(54,272,'Training  /  Does the correction point toward the answer?',27,ink,True)
txt(54,306,'Alignment in thousandths of a nat per role across 670 training groups. Higher is better.',19,muted)
panel(53,347,'Query alignment','alignment',-10,50,[-10,0,10,20,30,40,50])
panel(616,347,'Reference alignment','reference',-10,50,[-10,0,10,20,30,40,50])
txt(54,666,'External predictions  /  Did the centered correction help?',27,ink,True)
txt(54,700,'Millibits saved per byte versus the unchanged reader. Below zero means the forecast got worse.',19,muted)
panel(53,742,'Web   ·   98,304 bytes','Web',-.16,0,[-.16,-.12,-.08,-.04,0])
panel(616,742,'Technical   ·   four sites weighted equally','Technical',-.16,0,[-.16,-.12,-.08,-.04,0])
rect(33,1013,1114,158,soft)
txt(54,1046,'At update 32',21,ink,True)
for x,h in zip([451,624,790,926,1120],['Query align.','Ref. align.','Fit log gain','Web','Technical']):
    txt(x,1046,h,18,muted,True,'end')
for k,a in enumerate(arms):
    y=1080+33*k
    txt(54,y,labels[k],19,colors[k],True)
    for j,(x,f) in enumerate(zip([451,624,790,926,1120],['alignment','reference','log','Web','Technical'])):
        v=series(a,f)[-1][1]
        txt(x,y,(f'{v:+.2f}' if j<3 else f'{v:+.3f}').replace('-','−'),19,ink,False,'end')
txt(50,1203,'Fit log gain is in millinats per training query. The last two columns use the external plots’ byte units.',18,muted)
txt(50,1231,'All 67,927 external targets count across 201,024 bytes. The 16,973 eligible positions use three donors each.',18,muted)
txt(50,1259,'Markers show updates 0, 1, 8, 16 and 32. The alignment and likelihood curves nearly coincide. Lines guide the eye.',18,muted)
txt(50,1287,'Each training host keeps one role. Rotating roles would supervise more queries. These opened panels show means only.',18,muted)
out.append('</svg>')
svg='\n'.join(out)
ET.fromstring(svg)
(root/'roles.svg').write_text(svg+'\n',encoding='utf8')
