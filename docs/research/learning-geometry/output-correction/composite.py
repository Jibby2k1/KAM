import numpy as np,json
from pathlib import Path
d=json.load(open('results.json'))
m=np.array([v['metrics'] for v in d.values()])
c=np.array([v['compact'] for v in d.values()])
def calculate(u):
 full=u[...,0];byte=u[...,1];within=full-byte
 joint=byte[...,4]+within[...,0]
 rev=byte[...,0]+within[...,4]
 np.testing.assert_allclose(joint+rev,full[...,0]+full[...,4],atol=1e-11)
 return np.stack([full[...,k]-joint for k in (0,4,1,2)]+[full[...,0]-rev],axis=-1)
slabs={'Native':m[:,:,:,:,:,0],'Matched':m[:,:,:,:,:,1],'Letters':m[:,:,:,:,:,3],'Formatting':m[:,:,:,:,:,4],'Compact':c}
rows=['# Recombining the two fitted models','','Use the refit first-byte distribution and the ordinary model’s conditional distribution of tokens given that byte. All entries are average calibrated loss savings after 512 updates. The reverse column uses ordinary first bytes and refit conditionals relative to ordinary. The two composites require two forward passes. They give a diagnostic of where information changed, not a single-model accuracy result.','','| Slice | Source | vs ordinary | vs refit | vs fixed | vs exposure | Reverse |','|---|---|---:|---:|---:|---:|---:|']
out={}
for label,arr in slabs.items():
 a=calculate(arr).mean(4)*1000
 out[label]=a.tolist()
 for j,name in enumerate(['FineWeb','C4','arXiv','PubMed']):
  z=a[:,:,1,j,1,:].mean((0,1))
  rows.append('| '+label+' | '+name+' | '+' | '.join(f'{v:+.3f}' for v in z)+' |')
rows.append('\nMillinats per token for all slices except compact, measured in millibits per suffix byte. The compact series uses a different set of positions. Positive values favor the composite. These panels were opened previously.')
Path('composite.json').write_text(json.dumps(out))
Path('COMPOSITE.md').write_text('\n'.join(rows)+'\n')
