import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(name):return list(csv.DictReader(open(name+'.csv')))
scores=read('scores');tests=read('tests')
ink='#102f43';teal='#006f63';blue='#235fa9';red='#b4471e';gold='#91620b'
colors=[teal,gold,blue,red]
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink})
def values(city,arm,key):return np.array([float(r[key]) for r in scores if r['city']==city and r['arm']==arm])
fig,axs=plt.subplots(2,3,figsize=(13.4,7.8),sharey='row')
fig.subplots_adjust(left=.08,right=.98,top=.76,bottom=.18,hspace=.28,wspace=.12)
fig.text(.035,.917,'How the two city panels change during training',weight='bold',size=20)
fig.text(.035,.852,'Each line shows a radial model relative to matched dot attention. Higher is better. The legend identifies which layers differentiate the key penalty.',size=10.7)
for i,metric in enumerate(['cal','logrank']):
 for j,city in enumerate(['Seattle','Long Beach','Equal city']):
  ax=axs[i,j];ax.spines[:].set_visible(False);ax.grid(axis='y',alpha=.17)
  ax.axvspan(4,6.12,color='#edf2f4')
  ax.axhline(0,lw=1,color=ink)
  ax.tick_params(length=0,labelsize=9,pad=6)
  for k,c,m in zip('CNAB',colors,'Dso^'):
   ax.plot(1000*(values(city,'D',metric)-values(city,k,metric)),color=c,marker=m,lw=2.7 if k=='C' else 1.7,ms=4.5)
  ax.set_xticks(range(7),['0','32','128','512','1024','1536','2048'])
  ax.set_xlim(-.12,6.12)
  if i==0:ax.set_title(['Seattle · 257 meetings','Long Beach · 276 meetings','Equal city weights'][j],weight='bold',loc='left',pad=10)
  if not j:ax.set_ylabel(['Loss saved','Log rank reduction'][i],weight='bold')
fig.legend([Line2D([],[],color=c,marker=m) for c,m in zip(colors,'Dso^')],['Both layers','Neither','First only','Second only'],ncol=4,loc='lower center',bbox_to_anchor=(.5,.063),frameon=False)
fig.text(.035,.034,'Millinats per target. Checkpoints are evenly spaced. Shading marks ordinary training after count guidance ends. Only the last checkpoint tests transfer.',size=9.7)
fig.savefig('learning.png',dpi=155)
fig,axs=plt.subplots(1,2,figsize=(12.6,5.9),sharey=True,sharex=True)
fig.subplots_adjust(left=.21,right=.97,top=.74,bottom=.245,wspace=.13)
fig.text(.035,.915,'Which differences persist across starts and meeting dates?',size=18,weight='bold')
fig.text(.035,.845,'Positive values favor the first model. Each bar spans a paired interval adjusted for all eight tests.',size=11)
for j,k in enumerate(['cal','logrank']):
 ax=axs[j];ax.spines[:].set_visible(False);ax.axvline(0,color=ink,lw=1);ax.grid(axis='x',alpha=.2)
 ax.set_title(['Calibrated loss saved','Log rank reduction'][j],loc='left',size=12,weight='bold',pad=10)
 for i,pair in enumerate(['CD','CN','BA','ND']):
  r,=[v for v in tests if v['metric']==pair+'_'+k]
  x,a,b,s,l=[-1000*float(r[u]) for u in ['estimate','hi','lo','seattle','longbeach']]
  ax.errorbar(x,3-i,xerr=[[x-a],[b-x]],fmt='D',color=ink,ms=6,lw=1.4,capsize=3)
  ax.scatter([s,l],[3-i+.15,3-i-.15],s=31,c=[teal,red])
 ax.set_yticks([3,2,1,0],['Full radial vs dot','Both vs neither','Second vs first only','Neither vs dot'])
 ax.set_ylim(-.45,3.45);ax.tick_params(length=0,pad=7)
fig.legend([Line2D([],[],marker=m,color=c,ls='') for m,c in zip('Doo',[ink,teal,red])],['Equal-city mean','Seattle','Long Beach'],loc='lower center',bbox_to_anchor=(.5,.087),ncol=3,frameon=False)
fig.text(.035,.045,'Millinats per target. A comparison must also agree in both cities, in eight of nine starts and on both metrics to pass.',size=10)
fig.savefig('intervals.png',dpi=155)
