import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,json
e=json.load(open('effects.json'))
fig,axes=plt.subplots(1,2,figsize=(12,5.7))
fig.subplots_adjust(left=.093,right=.97,bottom=.22,top=.73,wspace=.31)
fig.text(.043,.89,'Move the spaces. Keep the same number of tokens.',fontsize=19,weight='bold',color='#173346')
fig.text(.043,.812,'Only the split inside selected token pairs changed. The bytes, vocabulary, sequence lengths and training updates stayed fixed.',fontsize=10.6,color='#405867')
for a,metric,label in zip(axes,['interaction','net'],['Dependence on the trained rule','Radial advantage over dot']):
 for k,c,off in [('S','#00776f',-.15),('M','#a84823',.15)]:
  for j,v in enumerate(e[k+'512'][metric].values()):
   a.scatter([j+off]*3,v['seeds'],s=40,facecolor='white',edgecolor=c,lw=1.5,zorder=4)
   a.plot([j+off-.105,j+off+.105],[v['mean']]*2,lw=3,color=c)
 a.set_xticks(range(4),['FineWeb','C4','arXiv','PubMed'])
 a.set_title(label,pad=12,fontsize=12);a.set_ylabel('Millibits per target byte')
 a.axhline(0,color='#657884',lw=.8,zorder=0);a.grid(axis='y',alpha=.12);a.spines[['left','right','top']].set_visible(False);a.tick_params(length=0,pad=6)
fig.legend(handles=[Line2D([],[],lw=3,color=c,label=l) for c,l in [('#00776f','Separate spaces'),('#a84823','Reattached spaces')]],loc='lower center',bbox_to_anchor=(.5,.061),ncol=2,frameon=False)
fig.text(.04,.032,'Each circle is one training seed. Lines show the mean. Left measures a switch intervention. Right compares models under their own scoring rule.',fontsize=9.4,color='#405867')
fig.savefig('shift.png',dpi=155)
