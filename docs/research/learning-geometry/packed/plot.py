from PIL import Image,ImageFont,ImageDraw
import sys,json
from pathlib import Path
r=Path(sys.argv[1])
data=json.loads((r/'aggregate.json').read_text())
sizes=json.loads((r/'sizes.json').read_text())
im=Image.new('RGB',(1600,895),'white')
d=ImageDraw.Draw(im)
ink='#192e46'
green='#007568'
rust='#ad441e'
gray='#526479'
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

def label(x,y,s,size=22,c=ink,a='mm',bold=False):
    font=chart_font(size,bold)
    d.text((x,y),s,fill=c,font=font,anchor=a)
label(55,48,'Exact two-token counts fit below the decoder budget',43,ink,'lm',True)
label(55,103,'Natural log loss per token  /  lower is better                                      Stored model size in decimal MB',26,gray,'lm')
for panel,x0,title in [('held',110,'Web   /   384 hosts'),('joss',895,'JOSS   /   227 papers')]:
    label(x0,166,title,29,ink,'lm',True)
    X=lambda v:x0+v*240
    Y=lambda v:705-(v-2.9)*200
    for i in range(6):
        v=3+.5*i
        d.line((x0,Y(v),X(2.524152),Y(v)),'#dbe3e8',2)
        label(x0-14,Y(v),f'{v:.1f}',20,gray,'rm')
        label(X(i/2),735,str(i/2),20,gray)
    d.line((X(2.524152),Y(5.5),X(2.524152),705),'#acb7c0',3)
    label(X(2.524152)-10,230,'2.524 MB cap',21,gray,'rm')
    prev=None
    for k,txt,dx,dy in [('zero','0 history',56,-23),('one','1 token',-30,32),('two16','16',-16,-29),('two8','8',18,-20),('two4','4',16,-22),('two2','2',8,-28),('two1','Exact',-32,30),('NB','N/B',-40,-9),('JM','J/M',-40,10)]:
        rec=data[panel]['scores'][k]
        x=X(sizes[k]['bytes']/1e6 if k in sizes else 2.524152)
        y=Y(rec['nll'])
        c=green if k.startswith('two') else rust if k in ('NB','JM') else ink
        if c==green:
            if prev:d.line((*prev,x,y),c,4)
            prev=x,y
        lo,hi=map(Y,rec['ci'])
        d.line((x,lo,x,hi),c,3)
        for z in (lo,hi):d.line((x-9,z,x+9,z),c,2)
        (d.rectangle if c==rust else d.ellipse)((x-6,y-6,x+6,y+6),c)
        label(x+dx,y+dy,txt,20,c,'mm',True)
label(55,801,'Two-token histories  /  minimum pair count 16, 8, 4, 2, 1 (exact)',24,green,'lm',True)
label(975,801,'Dot decoders  /  eight fits per method',24,rust,'lm',True)
label(55,855,'Opened diagnostics. Bars show nominal 95% cluster bootstrap intervals, with seeds resampled for decoders. Some bars lie inside marks.',22,gray,'lm')
im.save(r/'rate.png')
