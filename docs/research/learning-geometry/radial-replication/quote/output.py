import numpy as np
from pathlib import Path
lines=['| Panel | Dot original | Dot quote | Dot control | Dot bias | Radial original | Radial quote | Radial control | Radial bias |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for p,name in zip(['stdlib','numpy','xsum','bills','arxiv','c4','news','med'],['Python','NumPy','XSum','BillSum','arXiv','C4','News','PubMed']):
 a=np.load(p+'.npz')['fits']
 lines.append('| '+name+' | '+' | '.join('%.2f'%q for q in np.exp(a.mean((1,2))[:,:,0].T.ravel()))+' |')
Path('table.md').write_text('\n'.join(lines)+'\n')
