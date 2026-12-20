"""Reproduce the checkpoint and context figure from three aggregate tables only."""
import argparse
import csv
from html import escape
from itertools import product
import math
from pathlib import Path

PANELS = ('Web', 'Technical')
FAMILIES = PANELS + ('Godot', 'OpenTelemetry', 'Electron', 'CCOS')
ARMS = 'L F0 F1 F64 F216 one0 two0 one216 two216 last pair position frozen M1 HALF'.split()
CONTROL = [('F216', k) for k in 'L M1 HALF F0 F64 one216 two216 last pair position frozen'.split()]
CONTROL += [('one216', 'one0'), ('two216', 'two0')]
CONTROL += [(k, 'L') for k in 'F0 one0 two0 last pair position'.split()]
COLORS = ('#006D64', '#AB421A')
INK, GRAY, LINE, WASH = '#132D45', '#465D70', '#D6E1E7', '#F0F5F7'
UPDATES = (0, 1, 64, 216)
ROWS = (('F216','Full state'), ('two216','Two-token state'),
        ('one216','One-token state'), ('pair','Token pair ID'), ('last','Last token ID'))

def table(file, columns, expected):
    out = {}
    with Path(file).open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in columns)
            if key in out:
                raise ValueError(f'Duplicate key {key}')
            out[key] = row
    if set(out) != set(expected):
        raise ValueError(f'Unexpected keys in {file}')
    return out

def same(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError(f'Inconsistent aggregate {x}, {y}')

def read(means95, means96, decisions96):
    old = table(means95, ('family','arm'), product(FAMILIES,'M1 HALF C L A D K S U X Z'.split()))
    cur = table(means96, ('family','arm'), product(FAMILIES, ARMS))
    tests = table(decisions96, ('family','arm','ref'), ((p,a,b) for p in PANELS for a,b in CONTROL))
    for p in FAMILIES:
        for new, prior in [('F216','D'), ('L','L'), ('HALF','HALF'), ('M1','M1')]:
            for col in ('bpb','nll','ppl','targets','nbytes','eligible','seen'):
                same(cur[p,new][col],old[p,prior][col])
        for a in ARMS:
            r = cur[p,a]
            same(math.log(float(r['ppl'])), r['nll'])
            same(r['gain'],float(cur[p,'M1']['bpb'])-float(r['bpb']))
            for col in ('targets','nbytes','eligible','seen'):
                same(r[col],cur[p,'M1'][col])
            if a not in ('HALF','M1'):
                same(float(r['seen_gain'])+float(r['new_gain']),r['gain'])
    gains = {(p,a):1000*float(r['gain']) for (p,a),r in cur.items()}
    for a in ARMS:
        same(gains['Technical',a], sum(gains[p,a] for p in FAMILIES[2:])/4)
    intervals = {}
    for (p,a,b),r in tests.items():
        v,lo,hi = (float(r[k])*1000 for k in ('bpb_saved','lower','upper'))
        same(v,gains[p,a]-gains[p,b])
        if not math.isfinite(lo+hi) or hi<lo:
            raise ValueError('Invalid paired bounds')
        if (a,b)==('F216','two216'):
            if r['decision']!='unresolved' or not -.4<lo<0<hi<.4:
                raise ValueError('Review full versus two-token caption and axes')
            intervals[p] = (v,lo,hi)
    for p in PANELS:
        for a,_ in ROWS:
            if not 0<=gains[p,a]<=3: raise ValueError('Review bar limits')
        trajectory = [gains[p,'F'+str(t)] for t in UPDATES]
        if not -.4<min(trajectory) or max(trajectory)>3 or trajectory[-1]<=trajectory[0]:
            raise ValueError('Review checkpoint limits and interpretation')
    return gains,intervals

def fmt(v, places=2):
    return f'{v:.{places}f}'.replace('-', '−')

def draw(gains,intervals):
    title = 'Does the extra signal need the whole prefix?'
    desc = ('The M1 memory forecast stays fixed at step 216 and always sees the full prefix. '
            'Each probe is refitted. Points and bars show mean bits saved per 1,000 bytes over M1. ')
    for p in PANELS:
        desc += p+' at updates 0, 1, 64, 216 gives '+', '.join(fmt(gains[p,'F'+str(t)],3) for t in UPDATES)+'. '
        desc += ', '.join(name+' '+fmt(gains[p,a],3) for a,name in ROWS[1:])+'. '
        mean,lo,hi=intervals[p]
        desc += f'Full minus two-token savings {fmt(mean,3)}, adjusted interval {fmt(lo,3)} to {fmt(hi,3)}. '
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="920" viewBox="0 0 1300 920" role="img" aria-labelledby="title desc">',
           f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>']
    def label(x,y,s,size=20,fill=INK,bold=False,align='start'):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" font-size="{size}" font-weight="{700 if bold else 400}" font-family="Arial, sans-serif" fill="{fill}">{escape(str(s))}</text>')
    def rect(x,y,w,h,color):
        svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')
    def line(x,y,X,Y,color=LINE,w=1.5,dash=''):
        style=f' stroke-dasharray="{dash}"' if dash else ''
        svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{X:.2f}" y2="{Y:.2f}" stroke="{color}" stroke-width="{w}"{style}/>')
    def dot(x,y,i):
        color=COLORS[i]
        shape=(f'<circle cx="{x}" cy="{y}" r="8"' if i==0 else f'<path d="M {x} {y-10} l 10 10 -10 10 -10 -10 Z"')
        svg.append(shape+f' fill="{color}" stroke="white" stroke-width="2"/>')
    rect(0,0,1300,920,'white')
    label(39,36,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',16,COLORS[0],True)
    label(1260,36,'DOT ATTENTION    /    SIX PAIRED STARTS',16,GRAY,True,'end')
    label(37,94,title,46,INK,True)
    label(40,134,'The base forecast (M1) always uses the full prefix at update 216. We refit the probe for each set of extra inputs.',22,GRAY)
    rect(39,157,1222,53,WASH)
    label(56,191,'Bits saved per 1,000 bytes over M1',22,INK,True)
    label(450,191,'Higher is better',20,GRAY)
    for i,(x,txt) in enumerate([(911,'Web'),(1065,'Technical')]):
        line(x-20,184,x+20,184,COLORS[i],3,'7 5' if i else '')
        dot(x,184,i)
        label(x+30,191,txt,21,COLORS[i],True)
    label(39,256,'A   /   State from the full prefix',25,INK,True)
    label(39,289,'Training updates to the reader supplying the state',20,GRAY)
    label(652,256,'B   /   Change the extra input',25,INK,True)
    label(652,289,'Final states and simple token identifiers',20,GRAY)
    line(619,237,619,642)
    xpos=(105,248,391,534)
    def sy(v):return 580-84*v
    for k in [0,1,2,3]:
        y=sy(k)
        line(77,y,576,y,GRAY if k==0 else LINE,1.7 if k==0 else 1.3)
        label(58,y+7,k,19,GRAY,False,'end')
    for i,p in enumerate(PANELS):
        values=[gains[p,'F'+str(t)] for t in UPDATES]
        for j in range(3):
            line(xpos[j],sy(values[j]),xpos[j+1],sy(values[j+1]),COLORS[i],4,'9 6' if i else '')
        for x,v in zip(xpos,values):
            y=sy(v)
            dot(x,y,i)
            label(x,y+(-17 if i==0 else 31),fmt(v),21,COLORS[i],True,'middle')
    for t,x in zip(UPDATES,xpos):
        label(x,645,t,21,INK,True,'middle')
    def bx(v):return 840+115*v
    for k in range(4):
        line(bx(k),317,bx(k),621,GRAY if k==0 else LINE,1.5)
        label(bx(k),645,k,19,GRAY,False,'middle')
    for j,(arm,name) in enumerate(ROWS):
        y=345+62*j
        label(652,y+7,name,20,INK,j==0)
        for i,p in enumerate(PANELS):
            v=gains[p,arm];cy=y+(-12 if not i else 12)
            rect(bx(0),cy-7,bx(v)-bx(0),14,COLORS[i])
            label(bx(v)+11,cy+7,fmt(v),20,COLORS[i],True)
    rect(39,671,1222,164,WASH)
    label(58,707,'Full state minus two-token state',23,INK,True)
    label(58,747,'Web',19,COLORS[0],True)
    label(58,788,'Technical',19,COLORS[1],True)
    def cx(v):return 352+432*v
    for k in [-.4,0,.4]:
        line(cx(k),719,cx(k),797,GRAY if k==0 else LINE,1.5)
        label(cx(k),820,fmt(k,1) if k else '0',17,GRAY,False,'middle')
    for i,p in enumerate(PANELS):
        mean,lo,hi=intervals[p];y=741+41*i
        line(cx(lo),y,cx(hi),y,COLORS[i],4)
        for v in (lo,hi):line(cx(v),y-8,cx(v),y+8,COLORS[i],2.5)
        dot(cx(mean),y,i)
        label(549,y+7,fmt(mean,3)+'   ['+fmt(lo,3)+', '+fmt(hi,3)+']',19,COLORS[i],True)
    line(821,692,821,815,LINE,2)
    label(850,710,'Both intervals include zero.',25,INK,True)
    label(850,748,'We cannot establish a full-prefix',22,INK)
    label(850,778,'advantage or conclude that the',22,INK)
    label(850,808,'two probes are equivalent.',22,INK)
    label(40,870,'Held-out averages use equal weights across the four technical sites. Checkpoints are evenly spaced for display.',18,GRAY)
    label(40,899,'Paired 95% intervals use Web hosts or shared calendar dates, adjusted across 38 comparisons on previously studied sources.',18,GRAY)
    return '\n'.join(svg+['</svg>',''])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('means95','means96','decisions96','svg'):p.add_argument(k,type=Path)
    a=p.parse_args()
    a.svg.write_text(draw(*read(a.means95,a.means96,a.decisions96)),encoding='utf-8')
