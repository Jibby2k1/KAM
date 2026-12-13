from xml.etree.ElementTree import Element,SubElement,ElementTree
root=Element('svg',width='820',height='356',viewBox='0 0 820 356',xmlns='http://www.w3.org/2000/svg')
def add(tag,**kw):
    return SubElement(root,tag,{k.replace('_','-'):str(v) for k,v in kw.items()})
def label(x,y,t,size=15,color='#1c3348'):
    add('text',x=x,y=y,fill=color,font_family='Arial, sans-serif',font_size=size).text=t
add('rect',width=820,height=356,fill='#f7f9fa')
label(30,35,'Changing the edit geometry reverses the ranking',23)
label(30,60,'Relative sensitivity in a two-dimensional example with fixed probes and fixed Fisher matrix')
def pt(t,r):return 76+540*t,295-400*(r-1.3)
def ratios(t):
    x,y=1-.6*t,1+.6*t
    return 2*(9*x*x+12*x*y+8*y*y)/((9*x+4*y)*(x+2*y)),4*y/(x+2*y)
for r in (1.3,1.4,1.5,1.6,1.7,1.8):
    a,b=pt(0,r)
    label(32,b+4,str(r),13)
    add('line',x1=a,y1=b,x2=616,y2=b,stroke='#cfdae0')
for j,col in enumerate(['#006f7a','#bc511f']):
    pts=[pt(i/180,ratios(i/180)[j]) for i in range(181)]
    add('polyline',points=' '.join(f'{x:.3f},{y:.3f}' for x,y in pts),stroke=col,stroke_width=3,fill='none')
    x,y=pts[-1]
    label(x+12,y+5,['Probe (3, 2)','Probe (0, 1)'][j]+f'  {ratios(1)[j]:.3f}',15,col)
x,y=pt(1/3,ratios(1/3)[0])
add('line',x1=x,x2=x,y1=91,y2=295,stroke='#1c3348',stroke_dasharray='4 4')
add('circle',cx=x,cy=y,r=5,fill='#1c3348')
label(70,320,'t = 0');label(202,320,'Tie at t = 1/3');label(596,320,'t = 1')
label(66,341,'Identity',13);label(580,341,'Trace-two C',13)
ElementTree(root).write('crossover.svg',encoding='utf-8')
