import numpy as np,csv,matplotlib.pyplot as plt
from matplotlib.patches import Patch
r=[x for x in csv.DictReader(open('sensitivity.csv')) if x['inputs']=='ring']
fig,axes=plt.subplots(1,2,figsize=(12,6.4),sharey=True)
fig.subplots_adjust(left=.17,right=.97,top=.76,bottom=.20,wspace=.13)
col=['#117470','#615099','#cb592a']
for ax,scale,title in zip(axes,['raw','matched'],['As learned','Equal overall size']):
 rows=[v for v in r if v['scale']==scale]
 for j,row in enumerate(rows):
  left=0
  for k,c in zip(['amplitude','direction','features'],col):
   val=float(row[k])*100
   ax.barh(7-j,val,left=left,color=c,height=.65)
   if val>9:ax.text(left+val/2,7-j,f'{val:.1f}',color='white',ha='center',va='center',size=10)
   left+=val
   if k=='features':ax.text(102,7-j,f'{val:.1f}',color='#b14418',ha='left',va='center',size=10)
 ax.set(yticks=range(7,-1,-1),yticklabels=[{'ON':'Random','OC':'Random, centered','PN':'Diagonal','PC':'Diagonal, centered'}[q['arm']]+'  ·  '+q['block'] for q in rows],xlim=(0,112),xticks=[])
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5)
 ax.set_title(title,loc='left',weight='bold',fontsize=14)
fig.text(.035,.926,'How did the nonlinear query response change from update 128 to 512?',size=17,weight='bold',color='#192f46')
fig.legend(handles=[Patch(color=c,label=s) for s,c in zip(['Bend amplitude','Output direction','Bend direction and offset'],col)],loc='upper left',bbox_to_anchor=(.027,.89),frameon=False,ncol=3,fontsize=12)
fig.text(.035,.123,'Shares of the measured change (%)   ·   Rows identify the initialization, training choice and block number.',fontsize=11)
fig.text(.035,.066,'Equal overall size removes uniform growth. Individual bends can still gain or lose strength relative to one another.',size=10.5)
fig.savefig('factors.png',dpi=170)
