"""Draw exact illustrative examples with Pillow."""
import math
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
S=3
im=Image.new('RGB',(1100*S,420*S),'white')
d=ImageDraw.Draw(im)
dark='#152d42'; green='#00776b'; orange='#ae3a0c'; soft='#506375'; grid='#d4dee5'
def txt(x,y,label,size=16,col=dark,bold=False,anchor='lm'):
    root=Path('/System/Library/Fonts/Supplemental')
    font=root/('Arial Bold.ttf' if bold else 'Arial.ttf')
    if not font.exists(): font='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    d.text((x*S,y*S),label,fill=col,font=ImageFont.truetype(str(font),S*size),anchor=anchor)
def line(points,col=grid,width=1):
    d.line([(round(x*S),round(y*S)) for x,y in points],fill=col,width=width*S)
def dot(x,y,c):
    d.ellipse([(x-5)*S,(y-5)*S,(x+5)*S,(y+5)*S],fill=c)
def adam(g):
    return ((.9*.25+g)/1.9)/(math.sqrt((.95*.25**2+g**2)/1.95)+1e-8)
def loss(g,func):
    return math.log1p(math.exp(-.002*func(g)))
def delta(g,func):
    return (loss(.25,func)-loss(g,func))*1000
assert delta(.5,adam)<0<delta(.5,lambda g:g)
txt(30,32,'A    The same gradient change can hurt',22,bold=True)
txt(30,66,'Conditional loss saved vs. baseline, in millinats',17,soft)
txt(595,32,'B    A block can help alone and hurt jointly',22,bold=True)
txt(595,66,'Loss for a convex example, (1 − x − y)²',17,soft)
line([(566,20),(566,395)])
for left,right,yvals,row in [(88,397,[-.05,0,.05,.1,.15,.2,.25],lambda v:284-666*v),
                              (647,948,[0,.25,.5,.75,1],lambda v:317-200*v)]:
    for v in yvals:
        y=row(v)
        txt(left-10,y,f'{v:g}',15,soft,anchor='rm')
        line([(left,y),(right,y)],soft if v==0 else grid)
    for i in range(5):
        x=left+(right-left)*i/4
        label=f'{.25+i/16:.3f}'.rstrip('0') if left==88 else f'{i/4:g}'
        txt(x,343,label,15,soft,anchor='mm')
for fn,c,name in [(adam,orange,'AdamW'),(lambda g:g,green,'SGD')]:
    pts=[(88+309*i/400,284-666*delta(.25+i/1600,fn)) for i in range(401)]
    line(pts,c,3)
    dot(*pts[-1],c)
    txt(410,pts[-1][1],f'{name} {delta(.5,fn):+.3f}',15,c,True)
for y,c,name in [(0,green,'Rest absent'),(1,orange,'Rest present')]:
    pts=[(647+301*i/400,317-200*(1-i/400-y)**2) for i in range(401)]
    line(pts,c,3)
    dot(*pts[-1],c)
    txt(960,pts[-1][1],name,16,c,True)
txt(245,384,'Second training gradient',17,anchor='mm')
txt(796,384,'Fraction x of block edit applied',17,anchor='mm')
im.resize((1650,630),Image.Resampling.LANCZOS).save('steps.png')
