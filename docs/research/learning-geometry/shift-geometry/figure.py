import csv, matplotlib.pyplot as plt, numpy as np
rows=list(csv.DictReader(open('tests.csv')))
assert len(rows)==96
r={(x['panel'],x['arch'],x['test'],x['metric']):float(x['saving'])*1000 for x in rows}
fig,axes=plt.subplots(2,2,figsize=(10,6.5),sharex=True)
for j,p in enumerate(['manuals','projects']):
 for i,a in enumerate(['dot','radial']):
  ax=axes[i,j]
  def val(t,m='nll'):return r[p,a,t,m]
  net=[]
  for ix,k in enumerate(['B','R','remove']):
   l=val(k,'linear');c=val(k,'kl');s=val(k+'_VK')
   assert c>=0 and abs(l-c-s)<1e-8
   net.append(s)
   y=2-ix
   ax.barh(y,l,height=.39,color='#b9def0',label='First-order saving' if not ix else None)
   ax.plot([s,l],[y,y],lw=4,c='#ce692e',label='KL cost' if not ix else None)
   ax.scatter(s,y,s=40,color='#123a58',zorder=3,label='Net saving' if not ix else None)
   ax.annotate(f'{s:+.2f}',(s,y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
  assert abs(net[2]-sum(net[:2])-val('interaction'))<1e-8
  ax.set(yticks=[2,1,0],yticklabels=['Frequency','Residual','Both'],ylim=(-.6,2.73))
  ax.axvline(0,color='#596473',lw=1,ls=':')
  ax.spines[['right','top','left']].set_visible(False)
  ax.set_title(p.title()+'  /  '+a,loc='left',weight='bold')
  if i==1:ax.set_xlabel('Millinats saved per target')
axes[0,0].margins(x=.17)
fig.suptitle('How much of the predicted saving survives normalization?',weight='bold',fontsize=15)
h,l=axes[0,0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.055,1,.96))
fig.savefig('components.png',dpi=170)
