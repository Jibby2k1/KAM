import csv,numpy as np,matplotlib.pyplot as plt
r=list(csv.DictReader(open('aggregate.csv')))
assert len(r)==24
base=list(csv.DictReader(open('../coordinate-controls/sensitivity.csv')))
ink='#19354d';bg='#fbfaf6'
fig,ax=plt.subplots(figsize=(11.8,6.1),dpi=165);ax.set_facecolor(bg);fig.patch.set_facecolor(bg)
names=['Baseline','Input marker','Training only']
colors=['#53657f','#c16427','#087967']
for j,arm in enumerate('BFT'):
 cells=[x for x in r if x['arm']==arm and x['rule']=='mean']
 full=[x for x in base if x['arm']==arm]
 v=[sum(int(x['n_matched']) for x in full)]+[sum(int(x[k]) for x in cells) for k in ('within','exact','finite_matched')]
 for k,x in enumerate(v):
  y=k+.225*(j-1)
  ax.barh(y,x,height=.18,color=colors[j])
  ax.text(x+4,y,str(x),va='center',color=ink,fontsize=10)
 fig.text(.21+.235*j,.05,'●  '+names[j],color=colors[j],weight='bold',fontsize=11)
ax.set_xlim(0,282);ax.set_xticks([0,64,128,192,256]);ax.invert_yaxis()
ax.set_yticks(range(4),['Random pairs\nwithin tolerance','Spectral pairs\nwithin tolerance','Spectral pairs\nexact local match','Exact local match\nand finite KL in range'])
ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.16);ax.tick_params(length=0,pad=7,labelcolor=ink)
ax.set_xlabel('Matched measurements out of 256 per condition',labelpad=10)
fig.text(.05,.92,'Were the controls impossible or just hard to find?',fontsize=18,weight='bold',color=ink)
fig.text(.05,.856,'One CPU start at 128 updates. Tolerance is a factor of 1.25. Each measurement averages the two control signs.',fontsize=10.6,color=ink)
fig.subplots_adjust(top=.805,bottom=.21,left=.233,right=.96)
fig.savefig('coverage.png')
