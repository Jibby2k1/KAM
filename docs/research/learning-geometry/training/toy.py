"""Draw the four-observation counterexample. Run python3 toy.py to write toy.svg."""
from html import escape
from itertools import permutations
from math import exp, log, isclose
from statistics import mean

SCORES=(2/3,1/3,0.)
OBSERVED=1
EXAMPLES={
    'Biased':[(.75,.20,.05)]*4,
    'Centered':[(.15,.80,.05),(.05,.80,.15)]*2,
}
WIDTHS=(1/12,1/3)

def compute(rows):
    assert len(rows)==4 and all(isclose(sum(p),1) for p in rows)
    values=[SCORES[OBSERVED]-sum(x*s for x,s in zip(p,SCORES)) for p in rows]
    # One group per observation. Exclude self-pairs, including when values coincide.
    pairs=list(permutations(values,2))
    assert len(pairs)==12
    result={'values':values,'pairs':len(pairs),'bias':mean(values),
            'nll':mean(-log(p[OBSERVED]) for p in rows)}
    for suffix,width in zip(('fine','coarse'),WIDTHS):
        potential=mean(exp(-((x-y)/(2*width))**2) for x,y in pairs)
        result['H_'+suffix]=max(0.,-log(potential))
        result['A_'+suffix]=mean(exp(-.5*(x/width)**2) for x in values)
    return result

ink='#102946'
slate='#43586c'
light='#d1dbe2'
paper='#fafbf9'
orange='#ab451d'
teal='#006e64'

def figure():
    a,b=(compute(rows) for rows in EXAMPLES.values())
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="880" viewBox="0 0 1260 880" role="img" aria-labelledby="title description">',
         '<title id="title">A tight cluster can miss the target</title>',
         '<desc id="description">Four identical errors all lie at minus 0.2333. Four centered errors lie at plus and minus 0.0333. The biased forecasts have lower pairwise entropy but worse correntropy and log loss at both kernel widths.</desc>',
         '<g font-family="Arial, Helvetica, sans-serif">']
    def text(x,y,s,size=22,col=ink,weight=400,anchor='start',extra=''):
        out.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" {extra}>{escape(s)}</text>')
    def rect(x,y,w,h,color,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')
    def line(x1,y1,x2,y2,c=light,w=1.5,extra=''):
        out.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}" fill="none" {extra}/>')
    def dot(x,y,c):
        out.append(f'<circle cx="{x:.4f}" cy="{y:.4f}" r="9.5" stroke="#ffffff" stroke-width="2" fill="{c}"/>')
    def fmt(v):
        return ('−' if v<0 else '+' if v>0 else '')+f'{abs(v):.4f}'
    rect(0,0,1260,880,paper)
    rect(48,34,38,5,teal)
    text(102,42,'INFORMATION THEORETIC LEARNING',17,teal,700,extra='letter-spacing="1.8"')
    text(1212,42,'SYNTHETIC EXAMPLE',17,slate,700,'end','letter-spacing="1.5"')
    text(48,103,'A tight cluster can miss the target',51,ink,700)
    text(49,143,'The middle class occurs in all four cases. One forecast repeats the same mistake every time.',24,slate)
    rect(48,171,1164,300,'#edf2f5',16)
    # The two rows share one affine scale. Stack coincident observations vertically.
    x=lambda v:842+1780*v
    text(75,209,'Forecast',19,slate,700)
    text(308,209,'Projected error',19,slate,700)
    text(842,209,'Zero error',19,ink,700,'middle')
    line(842,221,842,405,ink,2.1,'stroke-dasharray="5 5"')
    for u in (-.3,-.2,-.1,.1):
        line(x(u),226,x(u),405,'#dbe3e8',1.3)
    for y,label,c,res,pr in [(267,'Biased',orange,a,20),(369,'Centered',teal,b,80)]:
        text(75,y-1,label,27,c,700)
        text(75,y+27,f'{pr}% on true class',19,slate)
        line(308,y,1109,y,'#a9bac8',1.7)
        for value in sorted(set(res['values'])):
            n=res['values'].count(value)
            for i in range(n):dot(x(value),y+(i-(n-1)/2)*21,c)
    # Annotate the common shift and the two distinct centered values.
    line(x(-7/30)+17,267,826,267,orange,2.2)
    line(x(-7/30)+17,261,x(-7/30)+17,273,orange,2.2)
    line(826,261,826,273,orange,2.2)
    rect(532,245,194,40,'#edf2f5',4)
    text(629,274,'All four at −0.2333',21,orange,700,'middle')
    rect(x(-1/30)-111,352,94,33,'#edf2f5',4)
    rect(x(1/30)+17,352,94,33,'#edf2f5',4)
    text(x(-1/30)-22,377,fmt(-1/30),21,teal,700,'end')
    text(x(1/30)+22,377,fmt(1/30),21,teal,700)
    for v in (-.3,-.2,-.1,0.,.1):
        text(x(v),433,('−' if v<0 else '+' if v else '')+f'{abs(v):.1f}',18,slate,400,'middle')
    text(75,433,'One dot per case',17,slate)
    text(48,518,'What each score rewards',30,ink,700)
    text(1212,516,'Arrows show which way is better.',19,slate,400,'end')
    # Column order stays fixed across both widths. The preferred value is shaded.
    items=[('Pairwise entropy ↓','Similar errors','H'),
           ('Correntropy ↑','Errors near zero','A'),
           ('Log loss ↓','Probability on the true class','nll')]
    for i,(title,sub,key) in enumerate(items):
        left=48+i*392
        rect(left,540,380,222,'#ffffff',12)
        line(left+5,541,left+375,541,light,2)
        text(left+18,578,title,26,ink,700)
        text(left+18,607,sub,19,slate)
        text(left+207,648,'Biased',19,orange,700,'middle')
        text(left+309,648,'Centered',19,teal,700,'middle')
        line(left+18,659,left+362,659)
        rows=[('σ = 1/12',key+'_fine'),('σ = 1/3',key+'_coarse')] if key!='nll' else [('Nats',key)]
        for j,(desc,k) in enumerate(rows):
            y=691+44*j
            text(left+18,y,desc,20,slate)
            for col,data,c in [(207,a,orange),(309,b,teal)]:
                best=data[k]==(max if key=='A' else min)(a[k],b[k])
                if best:rect(left+col-47,y-25,94,35,'#fceadf' if c==orange else '#dcf2ec',6)
                text(left+col,y,f'{data[k]:.4f}',21,c if best else ink,700 if best else 400,'middle')
        if key=='nll':text(left+18,735,'Independent of kernel width',18,slate)
    text(49,803,'Pairwise entropy sees the spacing between errors. Shifting every error together leaves it unchanged.',22,ink,700)
    text(49,841,'Class scores are ⅔, ⅓ and 0. Error = observed score − forecast mean score. Entropy uses 12 ordered pairs with no self-pairs.',18,slate)
    out.append('</g></svg>')
    return '\n'.join(out)+'\n'

if __name__=='__main__':
    with open('toy.svg','w',encoding='utf8') as f:
        f.write(figure())
