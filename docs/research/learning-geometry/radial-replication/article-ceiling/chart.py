import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np,csv
data=list(csv.DictReader(open('scores.csv')))
ink='#183850';bg='#fbfaf6'
cm=LinearSegmentedColormap.from_list('ocean',['#f0f1e8','#7ac2b2','#00766e','#123453'])
fig,axes=plt.subplots(1,4,figsize=(13,5))
fig.subplots_adjust(left=.09,right=.98,top=.68,bottom=.20,wspace=.11)
fig.set_facecolor(bg)
fig.text(.035,.89,'How much could a perfect choice of step size save?',color=ink,fontsize=20,weight='bold')
fig.text(.035,.796,'Hindsight savings in millinats per target. Each group gets its own step. The reference threshold is 5.00.',color=ink,fontsize=12)
for i,ax in enumerate(axes):
 b=['constant','thirds'][i//2];d=['raw','centered'][i%2]
 sub=[r for r in data if r['base']==b and r['direction']==d]
 v=np.array([float(r['oracle']) for r in sub]).reshape(4,5).T*1000
 ax.imshow(v,aspect='auto',vmin=0,vmax=5,cmap=cm)
 ax.set_title(b.capitalize()+'  /  '+d,fontsize=12,color=ink,pad=9)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7,colors=ink)
 ax.set_xticks(range(4),['DF','DL','RF','RL'])
 ax.set_yticks(range(5),['Reuters','Reviews','XSum','arXiv','C4'] if i==0 else ['']*5)
 for (y,x),value in np.ndenumerate(v):
  ax.text(x,y,f'{value:.2f}',color=ink if value<2.45 else 'white',ha='center',va='center',fontsize=11)
fig.text(.035,.073,'DF  dot full       DL  dot local       RF  radial full       RL  radial local                       Darker cells indicate larger possible savings.',color=ink,size=11)
fig.savefig('ceiling.png',dpi=155)
