import csv,glob,numpy as np
scores=list(csv.DictReader(open('scores.csv')))
def export(n,rows):
 with open(n+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
out=[]
for m in ('dot','radial'):
 for a in 'LCPQSE':
  fs=sorted(glob.glob(f'receipts/{m}-*-{a}.npz'))
  assert len(fs)==9
  norms=np.array([float(np.load(f)['offset_norm']) for f in fs])
  print(m,a,round(norms.mean(),4),np.round([norms.min(),norms.max()],4))
  for src in ['XSum','arXiv']:
   get=lambda arm:next(r for r in scores if r['model']==m and r['arm']==arm and r['source']==src and r['step']=='2048')
   x=get(a)
   nll=float(x['nll'])
   out.append(dict(model=m,arm=a,source=src,vector_norm=norms.mean(),nll=nll,ppl_change_pct=100*np.expm1(nll-float(get('B')['nll'])),accuracy_change_pp=100*(float(x['accuracy'])-float(get('B')['accuracy'])),zero_cost=1000*(float(x['zero'])-nll),replacement_cost=1000*(float(x['true'])-nll) if x['true'] else ''))
export('diagnostics',out)
