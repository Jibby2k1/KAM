"""Plot paired effects and adjusted whole-group intervals. Python 3, standard library."""
import csv
from pathlib import Path
from html import escape

base=Path(__file__).resolve().parent
with (base/'contrasts.csv').open() as f:
    data={(r['family'],r['arm'],r['effect']):r for r in csv.DictReader(f)}
ink='#122e45'
muted='#425b70'
teal='#007669'
amber='#ae461e'
line='#dce4e6'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="780" viewBox="0 0 1080 780" role="img" aria-labelledby="t d">',
     '<title id="t">Who benefits from recognizing the reference?</title>',
     '<desc id="d">When the fitted projection saw the reference, the matching reference improved reliably. The new query did not show clear improvement. Both training objectives showed this on Web and technical text.</desc>']
def label(x,y,txt,size=18,color=ink,bold=False,anchor='start'):
    weight=700 if bold else 400
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" font-family="Arial,sans-serif">{escape(txt)}</text>')
def rect(x,y,w,h,fill,r=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')
def stroke(x,y,u,v,color,width):
    svg.append(f'<path d="M {x} {y} L {u} {v}" stroke="{color}" stroke-width="{width}"/>')
def axis(x):return 460+x*20
rect(0,0,1080,780,'#f5f7f6')
label(38,39,'KAM     /     LEARNING FROM ERRORS                                     1,008 SMALL FITS     •     SIX STARTS',16,teal,True)
label(36,94,'Who benefits from a familiar reference?',43,ink,True)
label(38,132,'Fit on the same reference or swap in another one. Keep the new query and its options fixed.',21,muted)
rect(26,161,1028,432,'#ffffff',12)
label(49,203,'Training objective',17,muted,True)
label(222,203,'Scored on',17,muted,True)
label(643,203,'Millinats saved per match',17,muted,True,'middle')
label(1019,203,'Mean',17,muted,True,'end')
for v in range(-5,21,5):
    x=axis(v)
    stroke(x,247,x,567,muted if not v else line,2 if not v else 1)
    label(x,233,str(v).replace('-','−'),16,muted,False,'middle')
for i,f in enumerate(['Web','Technical']):
    top=261+167*i
    label(49,top,f+('   /   244 queries' if not i else '   /   285 queries'),18,ink,True)
    for j,a in enumerate(['narrow','log']):
        for k,(effect,role,color) in enumerate([('ref_gain','Reference',teal),('query_gain','New query',amber)]):
            r=data[f,a,effect]
            y=top+26+66*j+28*k
            lo,m,hi=(float(r[v])*1000 for v in ('lo_cell','mean','hi_cell'))
            assert -5<lo<m<hi<23
            if not k:label(49,y+18,['Entropy','Likelihood'][j],18,ink,True)
            label(222,y+6,role,17,color,True)
            stroke(axis(lo),y,axis(hi),y,color,3)
            for s in (lo,hi):stroke(axis(s),y-6,axis(s),y+6,color,2)
            svg.append(f'<circle cx="{axis(m)}" cy="{y}" r="6" fill="{color}"/>')
            label(1019,y+6,f'{m:+.2f}'.replace('-','−'),19,color,True,'end')
stroke(45,398,1030,398,line,1)
rect(26,610,1028,80,ink,10)
label(51,645,'The reference improved under both objectives.',24,'#ffffff',True)
label(51,674,'For the new query, each interval still includes zero.',21,'#ffffff')
label(37,728,'Whiskers resample groups with the same two tokens and position, adjusted for 32 comparisons.',17,muted)
label(37,756,'Positive values mean a better prediction. Four technical sites have equal weight. All panels were opened before.',17,muted)
(base/'reference.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
