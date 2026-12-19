"""Build an exact forecast-error comparison. Grid entries are conditional probabilities."""
import csv,html
from pathlib import Path
from fractions import Fraction as Q
D={float(r['delta']):r for r in csv.DictReader(open('exact.csv'))}
ink='#112e43';slate='#445f72';teal='#006e67';rust='#b34720';gray='#eaf0f3'
out=['<svg width="1080" height="558" viewBox="0 0 1080 558" xmlns="http://www.w3.org/2000/svg" role="img">','<title>Identical errors, different information</title>','<desc>A constant half forecast has the same balanced errors in three worlds. The product of two signs reveals an opposite pattern in the last two.</desc>']
def box(x,y,w,h,c):out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,s,n=20,c=ink,b=0,anchor='middle'):out.append(f'<text x="{x}" y="{y}" font-size="{n}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{anchor}" font-family="Arial, sans-serif">{html.escape(s)}</text>')
box(0,0,1080,558,'white')
txt(24,31,'KAM    /    INFORMATION-THEORETIC LEARNING                                        EXACT BINARY EXAMPLE',16,teal,1,'start')
txt(24,78,'Identical errors can hide opposite rules',42,ink,1,'start')
txt(24,111,'The reader always forecasts 50%. In each world, half the answers are yes.',23,slate,0,'start')
for x,delta,title in [(180,0,'No usable clue'),(540,.3,'Agreement predicts yes'),(900,-.3,'Difference predicts yes')]:
    r=D[delta]
    box(x-164,132,328,342,'#f6f8fa')
    txt(x,166,title,23,ink,1)
    txt(x,198,'Chance of yes, given both clues',17,slate)
    for i,a in enumerate((-1,1)):
        txt(x-33+96*i,232,'A −' if a<0 else 'A +',17,slate,1)
        for j,b in enumerate((1,-1)):
            if i==0:txt(x-95,288+71*j,'B +' if b>0 else 'B −',17,slate,1,'end')
            u=float(r['ab'])*a*b
            color=teal if u>0 else rust if u<0 else '#dce5ea'
            box(x-79+96*i,244+71*j,92,67,color)
            txt(x-33+96*i,289+71*j,f'{.5+u:.0%}',30,'white' if u else ink,1)
    txt(x,416,'Gain from using both clues',18,slate)
    txt(x,451,f"{float(r['correct_nats']):.3f} nats",26,ink,1)
txt(540,506,'Reading either clue alone still gives 50% in every world.',22,ink,1)
txt(540,539,'Only their relationship reveals the pattern. Using the opposite rule costs 0.639 nats per prediction.',19,slate)
Path('rules.svg').write_text('\n'.join(out+['</svg>'])+'\n')
