import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
def load(path):return list(csv.DictReader(Path(path).open()))
def col(table,field,**criteria):
 return np.array([float(r[field]) for r in table if all(r[k]==v for k,v in criteria.items())])
g=load('trajectory.csv')
a=load('aggregate.csv')
fig,(left,right)=plt.subplots(1,2,figsize=(12.6,5.8))
fg='#173453';sea='#097667';rust='#b14725'
plt.rcParams.update({'font.size':11})
fig.subplots_adjust(top=.73,left=.07,bottom=.19,right=.98,wspace=.44)
fig.text(.047,.905,'Spaces dominated the gate gradient. Log counts led on average.',color=fg,weight='bold',fontsize=18)
fig.text(.047,.82,'Three paired starts and 147,456 training targets per fit. Both article and documentation panels were previously examined.',color=fg,fontsize=11.5)
ratio=100*col(g,'absolute',subset='space')/col(g,'absolute',subset='all')
steps=np.array([0,12,48,96,144])
for i,y in enumerate(ratio.reshape(3,5)):
 left.plot(steps,y,color=[sea,rust,fg][i],marker='o',lw=2,label=f'Start {i+1}')
left.legend(loc='lower right',frameon=False)
left.set(xlabel='Training update',ylabel='Share of absolute gate gradient (%)',ylim=(0,102),xticks=steps)
left.set_title('How much signal follows a space?',loc='left',weight='bold',color=fg,pad=12)
left.grid(axis='y',alpha=.2)
arms='SFPG L'.replace(' ','')
for j,(k,lab,color) in enumerate([('articles','Articles',fg),('docs','Documentation',sea)]):
 def get(arm):return col(a,'nll',group=k,view='raw',subset='all',arm=arm)[0]
 vals=[1000*(get('D')-get(r)) for r in arms]
 y=np.arange(len(arms))+(j-.5)*.36
 bars=right.barh(y,vals,.33,label=lab,color=color)
 right.bar_label(bars,fmt='%.1f',padding=3,fontsize=10)
right.set(yticks=range(len(arms)),yticklabels=['Raw count','Self cap','Donor gate','Learned gate','Log count'],xlabel='Savings over plain dot (millinats per token)',xlim=(0,260))
right.legend(loc='lower right',frameon=False,fontsize=9)
right.set_title('Which memory rule improves prediction?',loc='left',weight='bold',color=fg,pad=12)
for ax in [left,right]:
 ax.spines[['top','right']].set_visible(False);ax.tick_params(length=0)
fig.text(.048,.04,'Left uses the same 12 training batches per start at every checkpoint. Right averages the log losses of each panel equally.',fontsize=10,color=fg)
fig.savefig('neural-counts.png',dpi=150)
