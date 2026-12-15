import numpy as np,matplotlib.pyplot as plt,csv
from matplotlib.patches import Rectangle
d=list(csv.DictReader(open('summary.csv')))
fig,axes=plt.subplots(1,3,figsize=(12.5,5.3),gridspec_kw={'width_ratios':[1,1,1.35]})
fig.subplots_adjust(left=.05,right=.978,bottom=.25,top=.74,wspace=.32)
ink='#183447';teal='#05776c';rust='#b8502b'
fig.text(.033,.907,'Can a single preference over keys explain every row?',size=18,weight='bold',color=ink)
fig.text(.033,.82,'Compare the same two keys across two visible queries. A shared preference must give the same difference in both rows.',size=11)
for i,ax in enumerate(axes[:2]):
 ax.set_aspect('equal')
 ax.set_xlim(-.5,3.5);ax.set_ylim(3.5,-.5)
 for y in range(4):
  for x in range(y+1):
   v=[1,3,0,2][x]+[0,0,2,1][y]+(i*3 if x==1 and y==3 else 0)
   mark=x in [0,1] and y in [2,3]
   col=(rust if i and y==3 else teal) if mark else '#e8eff2'
   ax.add_patch(Rectangle((x-.47,y-.47),.94,.94,facecolor=col))
   ax.text(x,y,str(v),ha='center',va='center',weight='bold',color='white' if mark else ink,fontsize=13)
 ax.set_xticks(range(4),list('ABCD'));ax.set_yticks(range(4),['1','2','3','4'])
 ax.set_xlabel(['B − A is 2 in both rows','B − A changes from 2 to 5'][i])
 ax.set_title(['Shared preference','Query-specific effect'][i],weight='bold',color=ink)
 ax.tick_params(length=0);ax.spines[:].set_visible(False)
ax=axes[-1]
for y,r in enumerate([z for z in d if z['arm']==z['block']=='all']):
 a=float(r['residual'])*1e6;b=float(r['shared'])*1e6
 ax.barh(y,a,color=teal,height=.53);ax.barh(y,b,left=a,color='#e6af59',height=.53)
 ax.text(a/2,y,'%.1f%%'%(100*a/(a+b)),color='white',weight='bold',ha='center',va='center',size=10)
ax.set_yticks([0,1],['128','512']);ax.set_ylim(1.6,-.6)
ax.set_title('Synthetic queries',weight='bold',color=ink);ax.set_xlabel('KL divergence (millionths of a nat)')
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(length=0)
fig.text(.034,.082,'Left and middle are examples of changes in scores. Rows are queries and columns are keys. Blank entries are hidden by the causal mask.',size=10)
fig.text(.034,.032,'Right shows the change after deleting the offset. Green remains after fitting one key preference per sequence and head. Gold is explained.',size=10)
fig.savefig('cycles.png',dpi=175)
