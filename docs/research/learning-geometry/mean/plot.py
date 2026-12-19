"""Rebuild the prediction and budget comparison from aggregate CSV tables."""
from pathlib import Path
import csv
from html import escape
base=Path(__file__).resolve().parent
def table(name):
    with (base/name).open(newline='') as f:
        return list(csv.DictReader(f))
votes={(r['site'],r['arm']):float(r['saved'])*1000 for r in table('votes.csv')}
budgets={(r['family'],r['comparison']):r for r in table('budgets.csv') if r['subset']=='all'}
effects={(r['family'],r['arm'],r['vs']):r for r in table('vote-contrasts.csv')}
ink='#122e45'
muted='#435d72'
teal='#017769'
blue='#2f5d97'
orange='#ae461e'
line='#dce4e6'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="914" viewBox="0 0 1080 914" role="img" aria-labelledby="t d">',
     '<title id="t">What did the memory need to store?</title>',
     '<desc id="d">Matching the last two tokens and voting for the word that followed preserves almost all of the error correction gain. A stronger oracle can surpass that gain at equal weight budget, but uses the answer.</desc>']
def label(x,y,txt,size=18,color=ink,bold=False,anchor='start'):
    weight=700 if bold else 400
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" font-family="Arial,sans-serif">{escape(txt)}</text>')
def rect(x,y,w,h,fill,r=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')
def stroke(x,y,u,v,color,width):
    svg.append(f'<path d="M {x} {y} L {u} {v}" stroke="{color}" stroke-width="{width}"/>')
rect(0,0,1080,914,'#f5f7f6')
label(38,40,'KAM    /    THREE MEMORIES                                         67,927 TARGETS     •     SIX STARTS',16,teal,True)
label(36,96,'What did the memory need to store?',43,ink,True)
label(38,131,'Find three passages with the same ending. Let each vote for the token that followed.',21,muted)
rect(26,160,1028,314,'#ffffff',10)
label(48,198,'A    /    Predictions made before seeing the answer',24,ink,True)
label(48,232,'All-token savings in thousandths of a bit per byte. Further right is better.',18,muted)
panels=['Web','Technical']
for j,x in enumerate((364,704)):
    f=panels[j]
    label(x,274,['Web','Technical, four sites'][j],19,ink,True)
    for i,(arm,name,color) in enumerate([('R0','Latest token vote',muted),('W0','Last two tokens vote',teal),('WW','Two-token mean error',blue)]):
        y=308+47*i
        if not j:label(49,y+6,name,18,color,True)
        v=votes[f,arm]
        rect(x,y-10,21*v,20,color,2)
        label(x+240,y+6,f'{v:.2f}',18,color,True)
    kept=votes[f,'W0']/votes[f,'WW']
    label(x,449,f'Votes retain {100*kept:.1f}% of the gain',17,teal,True)
rect(26,493,1028,297,'#ffffff',10)
label(48,534,'B    /    How much could a router with the answer recover?',23,ink,True)
label(48,567,'Match the total absolute weight allowed on the three donors. Each bar uses the same scale.',18,muted)
for j,x in enumerate((364,704)):
    f=panels[j]
    label(x,607,['Web','Technical'][j],19,ink,True)
    for i,(case,col,desc,color) in enumerate([
        ('low','lower_bpb','Original centered oracle',muted),
        ('high','mean_gain_bpb','Full mean error correction',blue),
        ('high','lower_bpb','Equal-budget centered oracle',orange)]):
        y=643+48*i
        if not j:label(49,y+6,desc,18,color,True)
        v=float(budgets[f,case][col])*1000
        rect(x,y-10,21*v,20,color,2)
        label(x+256,y+6,f'{v:.2f}',18,color,True)
rect(26,805,1028,88,ink,10)
label(48,838,'The vote worked without access to the answer.',22,'#ffffff',True)
label(48,869,'The oracle bars show achievable choices in hindsight. A trained router still has to find them.',18,'#ffffff')
(base/'effects.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
