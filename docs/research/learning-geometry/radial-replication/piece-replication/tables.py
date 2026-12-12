import csv,math
from pathlib import Path
def read(k):
 with open(k+'.csv') as f:return list(csv.DictReader(f))
r=read('contrasts');v=read('scores')
def contrast(c):
 z=next(t for t in r if t['decoder']==d and t['panel']==p and t['contrast']==c and t['adjusted']=='True')
 txt='{:.2f} [{:.2f}, {:.2f}] · {}/9'.format(*[float(z[k]) for k in ['millinats','lo','hi']],z['positive'])
 return '**'+txt+'**' if z['pass_positive']=='True' else txt
def scores(a,k):
 return float(next(t for t in v if t['decoder']==d and t['panel']==p and t['subset']=='all' and t['arm']==a)[k])
a=['| Model | PPL base / shuffled / marked | Top one % base / marked | Saving vs base | Saving vs shuffled |','|---|---|---|---|---|']
b=['| Model | Removal cost | Gain left | Extra cost vs shuffled on shared subset |','|---|---|---|---|']
for d in ['Dot','Radial']:
 for p in ['XSum','arXiv']:
  ppls=' / '.join('%.2f'%math.exp(scores(m,'nll')) for m in ['base','sham','flag'])
  acc=' / '.join('%.3f'%scores(m,'top1_pct') for m in ['base','flag'])
  a.append(f"| {d} · {p} | {ppls} | {acc} | {contrast('G')} | {contrast('vsSham')} |")
  b.append(f"| {d} · {p} | {contrast('H')} | {contrast('R')} | {contrast('H-S')} |")
Path('tables.md').write_text('\n'.join(a+['','## What remains when the marker disappears?','']+b)+'\n')
print(Path('tables.md').read_text())
