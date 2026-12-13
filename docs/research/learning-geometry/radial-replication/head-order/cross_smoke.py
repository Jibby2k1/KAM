"""Run a miniature 2x2 crossing through the production optimizer on CPU."""
from pathlib import Path
exec(Path('smoke.py').read_text().split('with tempfile.TemporaryDirectory()')[0].replace("replace('2049','3').replace('2048','2')","replace('2049','5').replace('2048','4').replace('32,128,512,1024,1536','1,2,3')"))
import itertools
with tempfile.TemporaryDirectory() as temp:
 os.chdir(temp)
 run.width=192
 run.kind='recent'
 for arch in ('dot','radial'):
  records={}
  for p,s in itertools.product(range(2),repeat=2):
   run.order=2*p+s
   early=[[0,1,2,3],[4,5,6,7]][::1-2*p]
   late=[[0,2,4,6],[1,3,5,7]][::1-2*s]
   schedule=t.tensor(early+late)
   run.trainone(52901,arch,'L',stream,[(w,a)],schedule,None)
   with np.load(f'recent-l{arch}-52901-{run.order}-L.npz') as z:
    records[p,s]=z['trace'],z['recent_mass'],z['rows']
  for p in (0,1):
   for k in range(3):
    n=2 if k==2 else 3
    np.testing.assert_array_equal(records[p,0][k][:n],records[p,1][k][:n])
  assert len({r[0][-1] for r in records.values()})==4
  assert len({r[0][0] for r in records.values()})==1
 print('Paired prefix trajectory equality, identical initialization and distinct final states passed for both scorers.')
