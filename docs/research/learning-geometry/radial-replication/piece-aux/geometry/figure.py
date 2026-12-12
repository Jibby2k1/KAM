from math import sqrt
from xml.etree.ElementTree import Element, SubElement, ElementTree
svg=Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 860 348',width='860',height='348')
def add(name,**kw):
    return SubElement(svg,name,{k.replace('_','-'):str(v) for k,v in kw.items()})
def label(x,y,t,size=14,color='#18334e'):
    add('text',x=x,y=y,font_size=size,font_family='Arial,sans-serif',fill=color).text=t
add('rect',width=860,height=348,fill='#f6f9fc')
label(26,31,'Fraction of native first-order loss decrease retained',21)
for j,title in enumerate(['Same learning rate','Same update length']):
    x=58+413*j
    label(x,63,title,17)
    def point(c,r):return x+(c+1)*161,278-100*r
    for y in [0,.5,1,1.5,2]:
        h=point(0,y)[1]
        add('line',x1=x,x2=x+322,y1=h,y2=h,stroke='#526e87' if y==1 else '#cedae4')
        label(x-27,h+4,f'{y:g}',12)
    for c in [-1,0,1]:label(point(c,0)[0]-5,295,f'{c:g}',12)
    for l,col in [(.25,'#357095'),(.5,'#08836c'),(.9,'#b34317')]:
        def val(c):
            return (1+l*c)/(sqrt(1+2*l*c+l*l) if j else 1)
        pts=[point(i/200,val(i/200)) for i in range(-200,201)]
        add('polyline',points=' '.join(f'{a:.2f},{b:.2f}' for a,b in pts),fill='none',stroke=col,stroke_width=2.4)
        if j:
            a,b=point(-l,val(-l))
            add('circle',cx=a,cy=b,r=4,fill=col)
            label(448+int(260*l),329,f'λ = {l}',14,col)
label(54,329,'Horizontal axis shows gradient cosine c',14)
ElementTree(svg).write('angle.svg',encoding='utf-8')
