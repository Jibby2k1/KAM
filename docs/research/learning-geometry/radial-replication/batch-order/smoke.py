"""Exercise the production training paths with short, synthetic CPU batches."""
from pathlib import Path
import tempfile,os
import torch as t
import numpy as np
import run
t.set_num_threads(1)
t.manual_seed(49807)
scope=vars(run)
exec(Path('measure.py').read_text().replace("'cuda'","'cpu'"),scope)
code=Path('run.py').read_text().split('def main')[0].split('from measure import observe')[1]
code=code.replace("'cuda'","'cpu'").replace('2049','3').replace('2048','2')
exec(code.replace('t.cuda.synchronize()', 'pass'),scope)
import extra
extra.observe=scope['observe']
exec(Path('extra.py').read_text().replace('2048','2').replace('from measure import observe',''),vars(extra))
run.extra=extra.extra
w=t.randint(2046,(8,151));a=t.rand(8,150)>.5
run.rare=t.ones(2046,dtype=t.bool)
run.epochhash=np.array(['a','b'])
run.dev=(t.randint(2046,(12,151)),t.rand(12,150)>.5)
run.order=0
stream=[w,a,a,a,a,a]
idx=t.arange(8).reshape(2,4)
with tempfile.TemporaryDirectory() as temp:
 os.chdir(temp)
 run.width=192
 from headmatch import write
 run.kind='recent'
 for arch in ('dot','radial'):
  task=24*(arch=='radial')
  fit=run.trainone(50111,arch,'L',stream,[(w,a)],idx,None)
  write(task,fit,run.dev,(w,a))
  with np.load(f'headmatch-{task}.npz') as data,np.load(f'recent-l{arch}-50111-0-L.npz') as ref:
   assert ref['suppressed0'].shape==(2,3,8,2)
   for l in range(2):
    np.testing.assert_allclose(ref['suppressed2'][l,data['heads'][l]],data['score'][l,7:9],atol=1e-10,rtol=0)
   assert data['score'].shape==(2,10,8,2) and data['sizes'].shape==(2,7,8)
   assert 0<data['cast_check'][0]<1e-5 and data['cast_check'][2]<=0
   assert data['restoration'].all() and data['sham'].all()
   np.testing.assert_array_equal(ref['recent_mass'][-1,:,:,0],data['dev_mass'])
   np.testing.assert_allclose(data['score'][0,0],ref['score2'][:,[1,3]],atol=1e-10,rtol=0)
 print('Both scorers passed synthetic retraining, state selection, sham and restoration.')
