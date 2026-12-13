import csv,numpy as np,matplotlib.pyplot as plt
def read(n):return list(csv.DictReader(open(n+'.csv')))
r=read('curves');v=read('finite')
fig,axes=plt.subplots(1,2,figsize=(12.6,5.7),dpi=160)
ink='#19354d';bg='#fbfaf6';fig.patch.set_facecolor(bg)
for j,ax in enumerate(axes):
 ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=6,labelcolor=ink)
 ax.set_title(['Change the geometry','Hold the direction rule fixed'][j],loc='left',color=ink,fontsize=13,weight='bold',pad=15)
a,b=axes
for j,(key,c,label) in enumerate(zip('BFT',['#53657f','#c16427','#087967'],['Baseline','Input marker','Training only'])):
 y=np.array([float(x['ratio']) for x in r if x['arm']==key]).reshape(4,101)
 t=np.linspace(0,1,101)
 a.fill_between(t,y.min(0),y.max(0),color=c,alpha=.16)
 a.plot(t,y.mean(0),c=c,lw=2.4)
 a.text(1.025,y.mean(0)[-1],label,va='center',color=c,weight='bold',fontsize=9.5)
a.set_xlim(-.01,1.38);a.set_ylim(0,26)
a.set_xticks([0,.25,.5,.75,1],['Raw','25%','50%','75%','Whitened'])
a.set_ylabel('Sensitivity relative to average direction')
a.axvspan(.067,.072,color='#b63835',alpha=.25)
for j,dist in enumerate(['0.1','0.5','1.0','2.0','erase']):
 get=lambda arm:np.array([float(r['mean_kl']) for r in v if r['arm']==arm and r['axis']=='white' and r['distance']==dist])
 vals=get('T')/get('B')
 c='#087967' if j<4 else '#bb5624'
 b.scatter(j+np.array([-.12,-.04,.04,.12]),vals,color=c,s=31,edgecolor=bg,zorder=3)
 b.plot([j-.22,j+.22],[vals.mean()]*2,color=c,lw=1.5)
b.set_xticks(range(5),['0.1','0.5','1','2','Erase'])
b.set_ylim(0,2.02);b.axhline(1,c=ink,lw=1,ls='--');b.set_ylabel('Output KL ratio   /   training only ÷ baseline')
b.set_xlabel('Fixed physical distance or full erasure')
fig.text(.052,.918,'A larger erasure effect can hide a weaker response per unit',color=ink,size=17,weight='bold')
fig.text(.052,.849,'One training start at 128 updates. Bands span the two decoders and two sources. Each dot on the right is one of those four cases.',color=ink,size=10)
fig.subplots_adjust(left=.092,right=.978,bottom=.19,top=.71,wspace=.26)
fig.savefig('scale.png')
