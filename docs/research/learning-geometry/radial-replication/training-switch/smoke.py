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
code=code.replace("'cuda'","'cpu'").replace('4097','5').replace('4096','4').replace('2048','2')
code=code.replace('(j<32)==', '(j<2)==')
exec(code.replace('t.cuda.synchronize()', 'pass'),scope)
import extra
extra.observe=scope['observe']
exec(Path('extra.py').read_text().replace('2048','2').replace('from measure import observe',''),vars(extra))
run.extra=extra.extra
w=t.randint(2046,(8,151));a=t.rand(8,150)>.5
run.rare=t.ones(2046,dtype=t.bool)
run.epochhash=np.array(['a','b'])
run.dev=(t.randint(2046,w.shape),~a)
run.order=0
stream=[w.repeat(4,1),a.repeat(4,1),a,a,a,a,-t.rand(32,150,dtype=t.double)*12]
idx=t.arange(8).reshape(2,4).repeat(2,1)
with tempfile.TemporaryDirectory() as temp:
 os.chdir(temp)
 run.width=192
 run.scope_name='local'
 from mix import save
 for arch in ('dot','radial'):
  pair=[run.trainone(50411,arch,'L',stream,[(w,a)],idx,arm) for arm in ('direct','rolled')]
  with np.load(f'local-direct{arch}-50411-0-L.npz') as d,np.load(f'local-rolled{arch}-50411-0-L.npz') as r:
   np.testing.assert_array_equal(d['score0'],r['score0'])
   np.testing.assert_allclose(d['weights'][0],r['weights'][0],rtol=0,atol=1e-12)
   assert d['trace'][-1]!=r['trace'][-1]
  task=24*(arch=='radial')
  save(task,w.numpy(),run.dev[0].numpy(),(w,a),pair)
  with np.load(f'mix-{task}.npz') as f:
   assert f['score'].shape==(5,8,4) and f['task']==task
   for i,p in enumerate(pair):
    assert f['beta'][1+i]==p[2] and all(b.patch is None for b in p[0].body[:2])
 # Corrupt both evaluation inputs and check that every training trace stays fixed.
 run.order=1
 run.dev=((run.dev[0]+71)%2046,~run.dev[1])
 for policy in ('direct','rolled'):
  run.trainone(50411,'dot','L',stream,[((w+181)%2046,~a)],idx,policy)
  with np.load(f'local-{policy}dot-50411-0-L.npz') as old,np.load(f'local-{policy}dot-50411-1-L.npz') as new:
   for field in ('trace','rows','scales','grads','weights'):
    np.testing.assert_array_equal(old[field],new[field])
   assert not np.array_equal(old['score4'],new['score4'])
   assert not np.array_equal(old['dev4'],new['dev4'])
 print('Paired training, mixture replay and development/evaluation perturbation invariance passed.')
