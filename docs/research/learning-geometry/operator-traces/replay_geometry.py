"""Regenerate the checkpoint plot from published coordinates, checking the geometry first."""
import csv
import json
from math import isclose, sqrt
from pathlib import Path
import runpy

rows = json.loads(Path('plane.json').read_text())
assert len(rows) == 30
with open('trace.csv') as f:
    trace = list(csv.DictReader(f))
with open('cross.csv') as f:
    cross = list(csv.DictReader(f))
assert len(trace) == 24 and len(cross) == 12

def close(a, b):
    assert isclose(a, b, abs_tol=1e-9, rel_tol=1e-9), (a, b)

for seed in range(71000,71003):
    at = {(r['source'],r['step']): r for r in rows if r['seed']==seed}
    norms = {(r['panel'],int(r['step'])):r for r in trace if int(r['seed'])==seed}
    scale = sqrt(sum(float(norms[p,256]['norm'])**2 for p in ['wire','bill'])/2)
    for r in cross:
        if int(r['seed'])!=seed:
            continue
        step = int(r['step'])
        a,b = at['wire',step], at['bill',step]
        for v in [a,b]:
            close(v['length']**2*(1-v['outside']), v['x']**2+v['y']**2)
            close(v['cos'],float(r['shared_cosine']))
            source = v['source']
            old = at[source,256]
            ref = norms[source,step]
            close(v['length']*scale,float(ref['norm']))
            # The switch vector lives in the plane so the dot product here is exact.
            dot = v['x']*old['x']+v['y']*old['y']
            close(dot/old['length']**2,float(ref['projection']))
            close(dot/old['length']/v['length'],float(ref['cosine']))
            close(float(ref['projection'])**2+float(ref['orthogonal'])**2,
                  (v['length']/old['length'])**2)
        # Cauchy-Schwarz bounds how much the unobserved directions can change cosine.
        projected = (a['x']*b['x']+a['y']*b['y'])/(a['length']*b['length'])
        assert abs(a['cos'] - projected) <= sqrt(a['outside']*b['outside'])+1e-9
        close(float(r['common_fraction']),.5+a['cos']*a['length']*b['length']/(a['length']**2+b['length']**2))
print('24 projections, 12 cosine bounds and pooled component fractions passed')
runpy.run_path('plot.py')
