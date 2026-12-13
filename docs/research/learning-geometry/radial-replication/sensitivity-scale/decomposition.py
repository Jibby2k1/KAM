import glob,csv,numpy as np
rows=sum([list(csv.DictReader(open(f))) for f in sorted(glob.glob('*.pt.csv'))],[])
assert len(rows)==24
def nums(r):return {k:(v if k in ['model','source','metric','arm'] else float(v)) for k,v in r.items()}
def write(f,rs):
 with open(f+'.csv','w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
write('spectrum',rows)
m={tuple(r[k] for k in ('model','source','metric','arm')):nums(r) for r in rows}
prev=list(csv.DictReader(open('../coordinate-paths/control.csv')))
for r in prev:
 v=m[r['model'],r['panel'],'white',r['arm']]
 np.testing.assert_allclose(float(r['ratio']),v['perp'],rtol=1e-9)
diff=[]
for (model,source,metric,a),r in m.items():
 np.testing.assert_allclose(r['ratio'],192*r['concentration']*r['efficiency'])
 if a=='B':continue
 b=m[model,source,metric,'B']
 item=dict(model=model,source=source,metric=metric,comparison=a)
 for k in ['ratio','concentration','efficiency']:
  item[k]=np.log(r[k]/b[k])
 np.testing.assert_allclose(item['ratio'],item['concentration']+item['efficiency'])
 diff.append(item)
write('decomposition',diff)
for metric in ('white','raw'):
 for a in 'BFT':
  v=[r for r in m.values() if r['metric']==metric and r['arm']==a]
  print(metric,a)
  for key in ['ratio','concentration','efficiency','alignment1','energy1','erank','min_top_gap','randommax']:
   y=[r[key] for r in v];print(key,'%.5g–%.5g'%(min(y),max(y)),end='  ')
  print()
for r in diff:
 if r['comparison']=='T':print(r['model'],r['source'],r['metric'],*[round(r[k],4) for k in ['ratio','concentration','efficiency']])
