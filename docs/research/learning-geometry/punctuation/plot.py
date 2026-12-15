import matplotlib.pyplot as plt,numpy as np,csv
a=np.genfromtxt('scores.csv',delimiter=',',skip_header=1)[:,1:4]*1000
fig,(l,r)=plt.subplots(1,2,figsize=(10,4.8),gridspec_kw={'width_ratios':[1,1.25]})
fig.subplots_adjust(left=.16,right=.95,bottom=.21,top=.72,wspace=.24)
fig.text(.045,.90,'What does the spline help predict?',size=20,weight='bold',color='#152e43')
fig.text(.045,.815,'Savings from keeping the learned bends active   /   millinats per token   /   positive helps',size=11,color='#435965')
for ax in [l,r]:
 ax.axvline(0,color='#627687',lw=1);ax.set_ylim(3.5,-.5)
 ax.set_yticks(range(4),['Abstracts','Kubernetes','Reuters','BillSum'] if ax==l else ['']*4)
 ax.tick_params(length=0,pad=6);ax.spines[:].set_visible(False)
for j in range(4):
 for ax,v in [(l,a[j,0]),(r,a[j,1:].sum())]:
  ax.barh(j,v,height=.43,color='#098372' if v>0 else '#bb4b24')
  ax.annotate(f'{v:+.3f}',(v,j),xytext=(5 if v>0 else -5,0),textcoords='offset points',va='center',ha='left' if v>0 else 'right',fontsize=10)
l.set_xlim(-.025,.325);r.set_xlim(-3.4,1.95)
l.set_title('Will it be punctuation?',fontsize=12,weight='bold',pad=10)
r.set_title('Which token within its class?',fontsize=12,weight='bold',pad=10)
fig.text(.045,.045,'Different horizontal scales   •   207,000 next tokens per run   •   three paired starts   •   previously examined sources',fontsize=10,color='#435965')
fig.savefig('split.png',dpi=165)
