import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
read=lambda n:list(csv.DictReader(open(n+'.csv')))
tests=read('tests')
names=['Reuters','Reviews','XSum','arXiv','C4','Books','Manuals','Reports','BillSum']
panels=['wire','reviews','xsum','arxiv','c4','books','manuals','reports','external']
fig,axes=plt.subplots(1,4,sharey=True,figsize=(14,7))
fig.subplots_adjust(top=.755,bottom=.175,right=.98,left=.125,wspace=.13)
ink='#112e49'
fig.text(.025,.92,'Can the decoder tell when a rare token is coming?',fontsize=21,color=ink,weight='bold')
fig.text(.025,.85,'Bits saved per 1,000 scored bytes    /    Positive favors the first method    /    Each panel has its own scale',fontsize=12,color='#445c70')
for ax,code,title in zip(axes,['HR','HA','HP','XR'],['State vs constant','State vs odds','State vs punctuation','Product vs constant']):
 ax.set_title(title,color=ink,fontsize=12,weight='bold')
 for i in [0,2,4,6,8]:ax.axhspan(i-.5,i+.5,color='#eff4f7',zorder=-2)
 ax.axvline(0,c='#8097a6',lw=1)
 for j in [4.5,7.5]:ax.axhline(j,c='#b3c8d1',lw=1)
 for r in tests:
  if r['first']+r['second']!=code:continue
  i=panels.index(r['source']);k=int(r['model']=='radial')
  y=i+.32*(k-.5)
  c=['#08766a','#a94815'][k]
  lo,x,hi=[float(r[p])*1000 for p in ['lo','estimate','hi']]
  ax.plot([lo,hi],[y,y],c=c,lw=1.4)
  ax.scatter([x],[y],s=30,marker='so'[k],facecolors=c if lo>0 or hi<0 else 'white',edgecolors=c,zorder=3)
 ax.spines[['left','top','right']].set_visible(False)
 ax.tick_params(axis='y',length=0,pad=9)
 ax.xaxis.set_major_locator(MaxNLocator(4))
ax.set_yticks(range(9),names);ax.set_ylim(8.5,-.5)
fig.text(.025,.084,'Green squares = dot     Orange circles = radial     Hollow markers = interval includes zero     Intervals adjust for 144 comparisons',fontsize=11,color=ink)
fig.text(.025,.035,'Five historical panels    /    Three full excerpt panels    /    One external bill panel    •    Nine paired starts',fontsize=10,color='#445c70')
fig.savefig('readout.png',dpi=150)
