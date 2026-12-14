import numpy as np
import csv
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
rows=[r for r in csv.DictReader(open('decomposition.csv')) if r['source']=='articles' and r['edit']=='2']
fig,axs=plt.subplots(1,2,figsize=(11,5))
fig.subplots_adjust(left=.14,right=.98,top=.73,bottom=.25,wspace=.43)
ink='#183247'
fig.text(.035,.903,'When does the extra prediction start to hurt?',color=ink,size=21,weight='bold')
fig.text(.035,.826,'Scientific abstracts   /   Initial savings in millinats per target   /   Fixed second-pass edit',color=ink,size=12)
for a,r in zip(axs,rows):
 v=np.array([float(r['s'+k])*1000 for k in ['11','12','21','22']]).reshape(2,2)
 a.imshow(v,cmap='BrBG',norm=TwoSlopeNorm(vmin=-10,vcenter=0,vmax=45),aspect='auto')
 a.set_title(r['model'].title(),weight='bold',color=ink)
 a.set_xticks([0,1],['Pass 1 ranking','Pass 2 ranking'])
 a.set_yticks([0,1],['Pass 1 values','Pass 2 values'])
 a.tick_params(length=0,pad=8,labelcolor=ink)
 a.spines[:].set_visible(False)
 for i,j in np.ndindex(2,2):
  a.text(j,i,f'{v[i,j]:+.2f}',color='white' if v[i,j]<0 or v[i,j]>32 else ink,ha='center',va='center',size=21,weight='bold')
fig.text(.035,.092,'Read across a row to exchange the token ranking at identical entropy. Read down a column to keep the ranking fixed.',size=11,color=ink)
fig.text(.035,.035,'Teal means a small positive edit helps. Brown means every common positive scale hurts on these fixed predictions.',size=11,color=ink)
fig.savefig('shift.png',dpi=180)
