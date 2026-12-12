import csv
from pathlib import Path
def read(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
def create(phase):
 tests=read(phase+'-tests');scores=read(phase+'-scores')
 headers=['| Decoder | Source | Model | Pass | NLL | Perplexity | Accuracy |','|---|---|---|---:|---:|---:|---:|']
 labels={'B':'Baseline','F':'Marked','S':'Shuffled input','T':'Timing loss','R':'Donor loss','E':'Token loss'}
 ss=[s for s in scores if s['arm'] in ('BFS' if phase=='base' else 'BTRE')]
 for s in sorted(ss,key=lambda s:(s['model'],s['source'],s['step'],s['arm'])):
  headers.append('| {} | {} | {} | {} | {:.5f} | {:.2f} | {:.3f}% |'.format(s['model'],s['source'],labels[s['arm']],int(s['step'])//1024,float(s['nll']),float(s['ppl']),100*float(s['accuracy'])))
 rows=['| Decoder | Source | Control | Savings (millinats) | Favorable | Decision |','|---|---|---|---:|---:|---|']
 for r in tests:
  pt=1000*float(r['saving'])
  txt=f'{pt:+.2f}'
  if phase!='pilot':txt+=' [{:+.2f}, {:+.2f}]'.format(1000*float(r['lo']),1000*float(r['hi']))
  call='descriptive' if phase=='pilot' else ('pass' if r['passed']=='True' else 'miss')
  rows.append('| {} | {} | {} | {} | {}/{} | {} |'.format(r['model'],r['source'],labels[r['control']],txt,r['wins'],r['n'],call))
 return '\n'.join(rows)+'\n', '\n'.join(headers)+'\n'
if __name__=='__main__':
 for p in ('base','aux','pilot'):
  if Path(p+'-tests.csv').exists():
   a,b=create(p);Path(p+'-table.md').write_text(a);Path(p+'-metrics.md').write_text(b)
