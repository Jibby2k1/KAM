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
 for run.width in (192,384):
  for arch in ('dot','radial'):
   from patch import write_patch
   pair=[run.trainone(50111,arch,'L',stream,[(w,a)],idx,False,arm) for arm in ('cc','cs')]
   task=(run.width//192-1)*48+24*(arch=='radial')
   write_patch(task,pair,run.dev,(w,a))
   def load(m):return np.load(str(run.width)+'-'+m+arch+'-50111-0-L.npz')
   with load('cc') as cc,load('cs') as cs,np.load(f'reciprocal-{task}.npz') as out:
    np.testing.assert_array_equal(cc['score0'],cs['score0'])
    assert ('both' in cs) and ('both' not in cc)
    assert out['task']==task and out['restored'].all()
    assert out['loss'].shape==(2,2,4,8) and out['derivative'].shape==(2,2,8)
    assert out['score'].shape==(2,3,8,2)
    np.testing.assert_array_equal(out['trace'],np.stack([cc['trace'],cs['trace']]))
    np.testing.assert_array_equal(out['beta'],[cc['dev2'][0],cs['altdev'][0]])
    for i,ref in enumerate((cc['score2'],cs['alt'])):
     np.testing.assert_allclose(out['score'][i,0],ref[:,[1,3]],atol=1e-10,rtol=0)
 print('Passed paired training, calibrated control replay, restoration and file schema checks.')
