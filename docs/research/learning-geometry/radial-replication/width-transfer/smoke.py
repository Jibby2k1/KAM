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
run.dev=(w,a)
run.order=0
stream=[w,a,a,a,a,a]
idx=t.arange(8).reshape(2,4)
with tempfile.TemporaryDirectory() as temp:
 os.chdir(temp)
 for run.width in (192,384):
  for arm in (None,'ss','cc'):
   for arch in ('dot','radial'):
    run.trainone(50111,arch,'L',stream,[(w,a)],idx,not arm,arm)
    def load(m):return np.load(str(run.width)+'-'+m+arch+'-50111-0-L.npz')
    with load(arm or 'l') as data,load('l') as ref:
     np.testing.assert_array_equal(data['score0'],ref['score0'])
     assert data['score2'].shape==(8,16)
     assert data['count']=={192:1711998,384:5191422}[run.width]+(6 if arm else 0)
     if arm:assert data['geometry2'].shape==(2,3,5) and data['alt'].shape==(8,16)
     if arm=='ss':assert data['sensitivity'].shape==(8,8)
 print('Both widths passed training, measurement, initial agreement, counts and oscillation checks.')
