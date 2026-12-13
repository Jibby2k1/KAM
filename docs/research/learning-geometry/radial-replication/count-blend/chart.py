import csv,numpy as np
import matplotlib.pyplot as plt
def read(n):return list(csv.DictReader(open(n+'.csv')))
scores=read('scores');tests=read('tests');groups=read('groups')
sources=['XSum','arXiv','C4']
fig=plt.figure(figsize=(12.4,8.2))
gs=fig.add_gridspec(2,3,height_ratios=[1.35,1],left=.09,right=.965,top=.82,bottom=.14,hspace=.52,wspace=.38)
fig.text(.05,.93,'When does the mixture beat both models?',fontsize=20,color='#132e47',weight='bold')
fig.text(.05,.876,'Every point compares the same next-token targets. The neural component uses local mixing and the marker in the right panel and lower row.',fontsize=10)
ax=fig.add_subplot(gs[0,:2])
colors=['#1f6095','#b24b24','#007561']
x=np.array([abs(float(r['count_nll'])-float(r['decoder_nll'])) for r in scores])
y=np.array([float(r['count_nll'])+float(r['decoder_nll'])-2*float(r['mix_nll']) for r in scores])
limit=max(x.max(),y.max())*1.09
ax.fill_between([0,limit],[0,limit],[limit,limit],color='#daefe9',alpha=.7)
ax.plot([0,limit],[0,limit],ls='--',color='#43675e')
for i,r in enumerate(scores):
 k=sources.index(r['source'])
 ax.scatter(x[i],y[i],marker='o' if r['model']=='dot' else 's',facecolor=colors[k] if r['arm']=='L' else 'white',edgecolor=colors[k],s=54)
ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='Absolute difference in component losses',ylabel='Disagreement on observed tokens')
ax.set_title('Above the diagonal, the mixture wins on mean loss',fontsize=11)
ax=fig.add_subplot(gs[0,2])
for i,s in enumerate(sources):
 for j,m in enumerate(['dot','radial']):
  r,=[z for z in tests if (z['source'],z['model'],z['arm'],z['against'])==(s,m,'L','counts')]
  a,b,c=[float(r[n]) for n in ('saving','lo','hi')]
  ax.errorbar(a,2-i+.12-.24*j,xerr=[[a-b],[c-a]],fmt='os'[j],color=colors[i],capsize=3)
ax.axvline(0,c='gray',lw=.8)
ax.set_yticks([2,1,0],sources)
ax.set_title('Against counts alone',fontsize=11)
ax.set_xlabel('Nats saved per target')
limit=1.1*max(abs(float(r['contrib_counts'])) for r in groups if r['arm']=='L' and r['partition']=='continuation')
for k,s in enumerate(sources):
 ax=fig.add_subplot(gs[1,k])
 for i,m in enumerate(['dot','radial']):
  v=[float(r['contrib_counts']) for r in groups if (r['source'],r['arm'],r['model'],r['partition'])==(s,'L',m,'continuation')]
  ax.bar(np.arange(3)+.19*(2*i-1),v,width=.34,color=colors[k],alpha=1-.5*i)
 ax.set_xticks(range(3),['Unseen','Seen','First step'])
 ax.axhline(0,c='gray',lw=.8);ax.set_ylim(-limit,limit);ax.set_title(s,weight='bold')
 if not k:ax.set_ylabel('Contribution vs counts')
for ax in fig.axes:ax.spines[['top','right']].set_visible(False)
fig.text(.05,.064,'Circle / darker bar = dot. Square / lighter bar = radial. Filled points use mixed inputs with the marker. Intervals adjust for all 48 tests.',fontsize=9)
fig.text(.05,.029,'Bottom row · Was this target seen after the exact pair in training? Contributions sum to the saving against counts in nats per target.',fontsize=9)
fig.savefig('blend.png',dpi=155)
