import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
p=np.load('tokens.npz')
labels=p['label'].reshape(128,4,16)[0]
z=[]
for j in range(18):
 with np.load(Path('receipts')/f'pair{2*(j//9)}_{1610+j%9}.npz') as a:
  z.append((a['1'][:,:8192].reshape(6,128,4,16)>0).mean(1))
z=np.array(z).reshape(2,9,6,4,16)
np.savez_compressed('response.npz',positive=z,labels=labels)
