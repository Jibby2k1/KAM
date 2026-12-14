from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).parent
def read(f):
 return list(csv.DictReader((root/(f+'.csv')).open()))
s=read('windows-scores')
tests=read('windows-tests')
fig,(a,b)=plt.subplots(1,2,figsize=(11.8,5.4),gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.077,right=.965,bottom=.25,top=.71,wspace=.34)
ink='#183446'
fig.text(.026,.9,'How far back does the extra readout look?',fontsize=19,color=ink,weight='bold')
fig.text(.026,.818,'256 development abstracts    /    16 starts    /    Base model and eligibility always see the full prefix',fontsize=11.5,color=ink)
x=np.arange(8)
for i,(m,c) in enumerate([('dot','#17776d'),('radial','#6653af')]):
 rows=[v for v in s if v['model']==m and v['slice']=='all']
 assert [int(v['window']) for v in rows]==[1,2,4,8,16,32,64,150]
 y=[float(v['fraction_of_full']) for v in rows]
 a.plot(x,y,marker=['o','s'][i],ls=['-','--'][i],color=c,lw=2,label=m.capitalize())
 t=[v for v in tests if v['model']==m and v['contrast'].startswith('late_full_minus_')][-4:]
 assert [int(v['contrast'].split('_')[-1]) for v in t]==[8,16,32,64]
 lo,z,hi=1000*np.array([[float(v[k]) for v in t] for k in ('low','mean','high')])
 b.errorbar(np.arange(4)+.15*(i-.5),z,yerr=[z-lo,hi-z],color=c,fmt=['o','s'][i],capsize=4,linewidth=2)
a.set_title('Share of the full gain retained',loc='left',color=ink)
a.set_xticks(x,['1','2','4','8','16','32','64','Full'])
a.set_ylim(.4,1.045);a.yaxis.set_major_formatter(PercentFormatter(1))
a.legend(frameon=False,loc='lower right')
b.set_title('Extra benefit of full history at positions 101–150',loc='left',color=ink,fontsize=11)
b.axhline(0,color='#82959f',lw=1)
b.set_xticks(np.arange(4),['8','16','32','64'])
b.set_ylabel('Millinats saved per target')
for ax in (a,b):
 ax.spines[['right','top']].set_visible(False)
 ax.grid(axis='y',alpha=.2)
 ax.set_xlabel('Last input tokens available to the readout')
fig.text(.026,.055,'Full = all available input tokens, up to 150. Bars use paired paper and start resampling adjusted for 56 comparisons.',size=10,color=ink)
fig.savefig(root/'history.png',dpi=160)
