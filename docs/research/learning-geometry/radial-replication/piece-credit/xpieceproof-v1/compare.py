from pathlib import Path
from itertools import permutations
import csv

def read(run, name):
    with (Path('..')/f'xpiece{run}-v1'/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))

edges = [e for e in read('reader', 'edges') if e['group']=='MLP' and e['step']=='1024']
paths = [p for p in read('paths', 'orders') if p['step']=='1024']
cells = read('interpolate', 'cells')
assert len(cells)==len(edges)==8 and len(paths)==48
def key(r):
    return r['decoder'], r.get('source',r.get('panel')), r['table']
assert len(set(map(key,cells)))==8
with Path('comparison.csv').open('w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['decoder','source','table','six_swap_mean','joint','joint_minus_swap','share_change_pp','abs_refinement'])
    for cell in cells:
        e, = [e for e in edges if key(e)==key(cell)]
        p = [p for p in paths if key(p)==key(cell)]
        assert sorted(v['order'] for v in p)==sorted(''.join(x) for x in permutations('AMR'))
        swap=sum(float(v['gain']) for v in p)/6
        assert abs(swap-float(e['credit']))<1e-12
        gap=float(cell['gap'])
        assert abs(float(e['reader'])-gap)<1e-10 and gap>0
        m=float(cell['M'])
        assert min(float(v['gain']) for v in p)<m<max(float(v['gain']) for v in p)
        out.writerow([*key(cell),swap,m,m-swap,100*(m-swap)/gap,abs(float(cell['deltaM']))])

from xml.etree.ElementTree import Element, SubElement, ElementTree
root=Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 920 414',width='920',height='414')
def add(tag,**kwargs):
    return SubElement(root,tag,{k.replace('_','-'):str(v) for k,v in kwargs.items()})
def label(x,y,t,size=14,color='#172a46',weight=400):
    add('text',x=x,y=y,font_size=size,font_family='Arial,sans-serif',fill=color,font_weight=weight).text=t
add('rect',x=0,y=0,width=920,height=414,fill='#f8fafc')
label(25,34,'Same path, different credit',21,weight=700)
label(25,60,'Perturbation of preference for k = 1',15)
for i in range(40):
    for j in range(40):
        x,y=(i+.5)/40,(j+.5)/40
        h=6*(x-y)*x*(1-x)
        add('rect',x=57+6*i,y=83+6*(39-j),width=6.1,height=6.1,fill='#087f78' if h>0 else '#b84627',fill_opacity=abs(h))
add('line',x1=57,y1=323,x2=297,y2=83,stroke='#172a46',stroke_width=2)
for x in (57,297):
    for y in (83,323):add('circle',cx=x,cy=y,r=4,fill='#172a46')
label(33,87,'1');label(33,327,'0');label(54,344,'0');label(292,344,'1')
label(15,209,'y');label(174,347,'x')
label(25,376,'Zero at every corner and on the diagonal.')
label(25,397,'The slope across the diagonal changes.')
label(393,34,'Measured change in feedforward share',21,weight=700)
label(393,60,'Joint interpolation minus six-order mean, percentage points',15)
for i in range(-1,4):
    x=645+i*61
    add('line',x1=x,x2=x,y1=80,y2=325,stroke='#344259' if i==0 else '#d1dce4')
    label(x-12,346,f'{i/10:.1f}',12)
for i,row in enumerate(csv.DictReader(Path('comparison.csv').open())):
    v=float(row['share_change_pp'])
    y=95+i*31
    label(393,y+5,'  '.join([row['decoder'],row['source'],row['table']]))
    color='#087f78' if v>0 else '#b84627'
    add('line',x1=645,x2=645+610*v,y1=y,y2=y,stroke=color,stroke_width=4)
    add('circle',cx=645+610*v,cy=y,r=4,fill=color)
    label(853,y+5,f'{v:+.3f}',14,color,600)
label(393,376,'Update 1,024 · nine starts per cell · opened panels')
label(393,397,'C and D identify the fixed embedding table.')
ElementTree(root).write('comparison.svg',encoding='utf-8')
