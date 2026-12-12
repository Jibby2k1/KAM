"""Generate the two-panel control comparison directly from the released summaries."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
data=json.loads((root/'aggregate.json').read_text())
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 498" width="1050" height="498" role="img"><title>Why a random vote makes the comparison look bigger</title><rect x="0" y="0" width="1050" height="498" fill="#f7faf9"/><g font-family="Arial, sans-serif" fill="#172f42">']
def label(x,y,s,size=19,bold=False,color='#172f42',align='start'):
    out.append(f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}" font-size="{size}" fill="{color}" text-anchor="{align}">{s}</text>')
def bar(x,y,w,h,col):out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')
teal='#007364';gold='#a3471c';muted='#415d71'
label(36,49,'How much does choosing the right continuation help?',31,True)
label(36,85,'Extra loss relative to a correct long match   /   millinats per token   /   lower is better',21,False,muted)
for x,col,text in [(36,teal,'Cost of using only the last token'),(509,gold,'Additional cost of randomizing the vote')]:
    bar(x,112,23,20,col);label(x+34,129,text,19,True,col)
for i,(key,name) in enumerate([('web','384 Web hosts'),('historical','27 surname groups')]):
    y=173+139*i
    label(36,y,name,22,True)
    m=data[key]['metrics'];a=m['target']['mean'];b=m['cyclic_noise']['mean']
    for j,(prefix,c) in enumerate([('One-token vote',0),('Random rotation',b)]):
        s=y+12+j*42
        label(36,s+24,prefix,18)
        bar(243,s,28*a,32,teal);label(251,s+23,f'{a:.2f}',18,True,'white')
        if c:
            bar(243+28*a,s,28*c,32,gold);label(252+28*a,s+23,f'+{c:.2f}',18,True,'white')
        if c:label(258+28*(a+c),s+24,f'{a+c:.2f}',19,True)
label(36,467,'Every cyclic shift is equally likely. Averaging the votes before scoring recovers the one-token predictor.',18,False,muted)
out.append('</g></svg>')
(root/'controls.svg').write_text('\n'.join(out)+'\n')
