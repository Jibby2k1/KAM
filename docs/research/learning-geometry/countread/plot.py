from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json,sys
r=Path(sys.argv[1])
data=json.loads((r/'aggregate.json').read_text())
im=Image.new('RGB',(1480,875),'white')
d=ImageDraw.Draw(im)
ink='#162e47'
gray='#476079'
teal='#007667'
rust='#b3481b'
def chart_font(size, bold):
    arial = "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf"
    dejavu = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
    for path in (arial, dejavu):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    from matplotlib import get_data_path
    return ImageFont.truetype(str(Path(get_data_path()) / 'fonts' / 'ttf' / dejavu), size)

def label(x,y,msg,size=23,color=ink,bold=False,anchor='lm'):
    f=chart_font(size,bold)
    box=d.textbbox((x,y),msg,font=f,anchor=anchor)
    assert box[0]>=0 and box[2]<1480
    d.text((x,y),msg,font=f,fill=color,anchor=anchor)
label(50,55,'Matching longer suffixes improves the local vote',43,ink,True)
label(50,110,'Savings in millinats per target with a fixed two-token count model. Higher is better.',27,gray)
for i,(panel,title) in enumerate([('held','Web  /  384 hosts'),('joss','JOSS  /  227 papers')]):
    x=55+i*720
    a=data[panel]
    label(x,186,title,30,ink,True)
    label(x,236,'Composite vote compared with',23,gray)
    for tick in range(0,201,50):
        u=x+185+tick*1.83
        d.line((u,268,u,477),'#d8e1e9',2)
        label(u,502,str(tick),20,gray,False,'mm')
    for j,(k,name) in enumerate([('BM','Bare counts'),('CM','One-token vote'),('SM','Rotated vote')]):
        y=302+j*70
        label(x,y,name)
        rec=a['savings'][k]
        l,h=[x+185+t*1830 for t in rec['adjusted']]
        mid=x+185+rec['mean']*1830
        d.line((l,y,h,y),teal,3)
        for pt in [l,h]:d.line((pt,y-7,pt,y+7),teal,2)
        d.ellipse((mid-3,y-5,mid+3,y+5),fill=teal)
        label(x+647,y,f"{rec['mean']*1000:.1f}",24,teal,True,'rm')
    label(x,578,'Composite gain over bare counts',25,ink,True)
    for j,(k,name) in enumerate([('hit','Hits'),('miss','Misses')]):
        val=a['parts']['M'][k]['contribution']*1000
        y=637+j*60
        label(x,y,name)
        u=x+195
        v=u+val*1.55
        color=teal if val>0 else rust
        d.rectangle((min(u,v),y-14,max(u,v),y+14),fill=color)
        label(x+647,y,f'{val:+.1f}',24,color,True,'rm')
    d.line((u,611,u,722),ink,2)
label(52,778,'Bars use all targets as the denominator. When no slot matches, predictions stay unchanged.',23,gray)
label(52,822,'Whiskers show paired bootstrap intervals adjusted across 16 tests. Both panels were previously examined.',23,gray)
im.save(r/'gain.png')
