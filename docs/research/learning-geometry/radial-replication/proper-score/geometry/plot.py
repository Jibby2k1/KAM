import csv
import matplotlib.pyplot as p
import numpy as np
rows=list(csv.DictReader(open('geometry.csv')))
x=np.arange(len(rows))
ink='#193348';colors=['#12796c','#94411d']
p.rcParams.update({'text.color':ink,'axes.titlecolor':ink,'axes.edgecolor':'#9fb2ba','xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False})
f,axes=p.subplots(1,2,figsize=(12,5.4))
f.subplots_adjust(left=.08,right=.97,bottom=.27,top=.73,wspace=.23)
f.text(.045,.90,'Smoothing can nearly silence an unlikely target',weight='bold',size=20)
f.text(.045,.82,'Fixed count predictor   /   19,200 development targets   /   Medians within six probability ranges',size=12)
for i,key in enumerate(['target','cosine']):
 ax=axes[i]
 y=np.array([float(r[key]) for r in rows])
 if i==0:
  y*=100
  ax.set_yscale('log')
  ax.set_ylim(.03,380)
  ax.set_yticks([.1,1,10,100],['0.1%','1%','10%','100%'])
 else:ax.set_ylim(0,1.15)
 ax.grid(axis='y',color='#e4eaed')
 ax.set_axisbelow(True)
 ax.set_title(['Target gradient retained   /   log scale','Direction relative to ordinary training'][i],weight='bold',loc='left',size=12)
 ax.plot(x,y,'o-',lw=2.4,ms=7,c=colors[i])
 for j,val in enumerate(y):
  ax.annotate((f'{val:.2g}%' if i==0 else f'{val:.3f}'),(j,val),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
 ax.set_xticks(x,['<0.01','0.01–0.1','0.1–1','1–10','10–100','≥100'],fontsize=9)
 ax.set_xlim(-.45,5.45)
f.text(.5,.151,'Probability of the observed token divided by uniform probability',ha='center',weight='bold',size=11)
f.text(.045,.055,'Left compares the target logit. Right compares the full gradient by cosine, where 1 means identical direction. No neural fits enter this diagnostic.',size=9)
f.savefig('geometry.png',dpi=160)
