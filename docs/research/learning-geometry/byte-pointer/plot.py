import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
s=json.load(open('summary.json'));t=json.load(open('trace.json'))
fig,(a,b)=plt.subplots(1,2,figsize=(11.7,5.2))
fig.subplots_adjust(top=.724,bottom=.25,left=.08,right=.97,wspace=.42)
fig.text(.055,.89,'When does a decoder learn to trust its memory?',weight='bold',color='#123549',fontsize=18)
fig.text(.055,.81,'A match uses the last four visible bytes. The control points to an unrelated location in the same prefix.',color='#405666',fontsize=11)
for ax in (a,b):
 ax.grid(axis='y',color='#dee5ef');ax.set_axisbelow(True)
 for sp in ax.spines.values():sp.set_visible(False)
 ax.tick_params(length=0,pad=6)
for k,c,label in [('W','#116f7c','Original'),('F','#c65b25','Free merges')]:
 for arm,ls in [('learn','-'),('sham','--')]:
  v=np.vstack([np.array(t[k+q+arm])[:,:,1] for q in ('dot','radial')])*100
  x=np.arange(16)*32+16.5
  a.plot(x,v.mean(0),ls,color=c,lw=2.5,label=label+('' if arm=='learn' else ' control'))
  a.fill_between(x,v.min(0),v.max(0),color=c,alpha=.11)
a.scatter([0],[30],color='#243954',s=25)
a.set_title('Average weight on available matches',pad=10)
a.set_xlabel('Training update');a.set_ylabel('Copy weight (%)')
a.set_ylim(-2,55);a.set_xticks([0,128,256,384,512])
a.legend(frameon=False,ncol=2,fontsize=8,loc='upper center')
for j,(ctrl,c,label) in enumerate([('raw','#46618b','Original decoder'),('fixed','#078474','Fixed 30% vote')]):
 x=np.arange(4)+(j-.5)*.34
 v=[s[k]['joss']['gain'][ctrl] for k in ['Wdot','Wradial','Fdot','Fradial']]
 a0=np.array([z['mean'] for z in v])*1000
 err=np.abs(np.array([z['interval'] for z in v]).T*1000-a0)
 b.bar(x,a0,width=.315,color=c,label=label,yerr=err,error_kw=dict(capsize=3,elinewidth=1))
b.set_xticks(range(4),['Dot','Radial','Dot','Radial'])
b.text(.24,-.17,'Original',transform=b.transAxes,ha='center')
b.text(.76,-.17,'Free merges',transform=b.transAxes,ha='center')
b.axvline(1.5,color='#b3c5cd',lw=1)
b.set_ylim(0,96);b.legend(ncol=2,loc='upper center',fontsize=8,frameon=False)
b.set_title('JOSS savings over each baseline',pad=10);b.set_ylabel('Millibits per byte saved')
fig.text(.055,.045,'Curves show 32-update averages over both attention rules and three seeds. Bars use paired intervals over 227 papers.',fontsize=10,color='#405666')
fig.savefig('trust.png',dpi=115)
