import csv,hashlib,itertools,numpy as np
from pathlib import Path
def records(p):
 assert Path(str(p)+'.sha256').read_text().split()==[hashlib.sha256(p.read_bytes()).hexdigest(),p.name]
 with np.load(p) as f:return dict(f)
def rows(filename,cols):
 with open(filename+'.csv') as f: data=list(csv.DictReader(f))
 d={tuple(x[k] for k in cols):x for x in data}
 assert len(d)==len(data)
 return d
p=rows('periods',['model','arm','seed','end'])
c=rows('curves',['model','arm','end'])
assert len(p)==180 and len(c)==512
for m,a in itertools.product(('dot','radial'),'LH'):
 v=[]
 for i in range(46101,46110):
  name=f'{m}-{i}-{a}.npz'
  z=records(Path('receipts')/name)
  ref=records(Path('../xpieceinterf-v1/receipts')/name)
  for k in ref:np.testing.assert_array_equal(z[k],ref[k])
  x=z['cert']
  n=x[:,6]
  r=x[:,4]
  assert np.all(np.sqrt(x[:,2])>=np.abs(r-1)-1e-9)
  assert np.all(x[:,3]>=x[:,2]-1e-9)
  np.testing.assert_array_equal(x[:,2]<1,z['track'][:,2]*4800*n<1)
  np.testing.assert_array_equal(x[:,3]<1,z['rows'][:,1]*2400*n<1)
  b=np.column_stack([x[:,2]<1,x[:,3]<1,r<=0,x[:,5]<=0,r,x[:,5]])
  v.append(b)
  for lo,hi in zip([0,32,128,256,512],[32,128,256,512,2048]):
   y=p[m,a,str(i),str(hi)]
   assert int(y['start'])==lo+1 and int(y['n'])==hi-lo
   for k,j in enumerate(['square_ok','log_ok','wrong','shift_wrong']):
    assert int(y[j])==b[lo:hi,k].sum()
   for k,j in enumerate(['ratio','shift']):
    np.testing.assert_allclose(float(y[j]),b[lo:hi,k+4].mean(),atol=1e-12)
 summary=np.stack(v).reshape(9,128,16,6).mean((0,2))
 for j,u in enumerate(summary):
  y=c[m,a,str(16*j+16)]
  vals=[float(y[k]) for k in ['square_ok','log_ok','wrong','shift_wrong','ratio','shift']]
  np.testing.assert_allclose(vals,u,atol=1e-12)
print('36 replay identities. Float32 loss reconstruction and double sign classifications match at all 73728 steps. All 180 period and 512 curve count and projection summaries passed.')
