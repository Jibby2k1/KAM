import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
from matplotlib.colors import SymLogNorm
data=list(csv.DictReader(open("starts.csv")))
rows=[]
for a in ('dot','radial'):
 for m in ('remote','cal'):
  d={int(x['start']):float(x['gap']) for x in data if x['layer']=='2' and x['arch']==a and x['metric']==m}
  rows.append([d[j] for j in range(12)])
v=np.array(rows)
v=v/np.abs(v).max(axis=1,keepdims=True)
fig,ax=plt.subplots(figsize=(11,4.3))
fig.subplots_adjust(left=.22,right=.98,top=.7,bottom=.26)
ax.imshow(v,aspect='auto',cmap='BrBG',norm=SymLogNorm(.002,vmin=-1,vmax=1))
for i,j in np.ndindex(v.shape):
 ax.text(j,i,'+' if v[i,j]>0 else '−',ha='center',va='center',fontsize=15,color='white' if abs(v[i,j])>.06 else '#122d35')
ax.set_yticks(range(4),['Dot   /   attention','Dot   /   loss','Radial   /   attention','Radial   /   loss'])
ax.set_xticks(range(12),range(1,13));ax.xaxis.tick_top()
ax.tick_params(length=0,pad=8);ax.spines[:].set_visible(False)
fig.text(.035,.89,'When does shuffling change the role of a head?',weight='bold',size=20,color='#152e42')
fig.text(.035,.80,'Each column follows one initialization and shuffle bundle. The first pass uses a constant learning rate.',size=11)
fig.text(.035,.13,'Teal (+) means the first 128 batches mattered more. Brown (−) means the next 896 mattered more.',size=11)
fig.text(.035,.05,'Shading uses a separate symmetric log scale in each row. Layer 2, PNNL. Loss measures the effect of blocking older context.',size=10)
fig.savefig('order.png',dpi=155)
