import matplotlib.pyplot as plt,numpy as np,csv
from matplotlib.ticker import MaxNLocator
rows=list(csv.DictReader(open('trajectory.csv')))
models=['dot-L','dot-C','radial-L','radial-C']
def extract(n,k):return np.array([float(r[k]) for r in rows if r['model']==n])
ink='#172f43';palette=['#20669a','#b14623']
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a0adbb'})
fig,axes=plt.subplots(2,3,figsize=(13,7.2))
fig.subplots_adjust(top=.79,bottom=.17,hspace=.53,wspace=.23,left=.07,right=.975)
fig.text(.065,.935,'Does the count teacher change which tokens rise to the top?',fontsize=20,weight='bold')
fig.text(.065,.88,'Nine paired starts    /    Five previously examined sources    /    192,000 target positions per checkpoint and fit',fontsize=12)
x=np.arange(7)
for ai,ax in enumerate(axes.flat):
 ax.grid(axis='y',alpha=.23)
 ax.set_axisbelow(True)
 ax.yaxis.set_major_locator(MaxNLocator(5))
 ax.set_xticks(x,['0','32','128','512','1,024','1,536','2,048'],fontsize=8)
 ax.tick_params(length=0,pad=5)
 ax.axvspan(4,6.1,color='#f0f3f6',zorder=-5)
 ax.set_xlim(-.13,6.13)
 if ai>=3:ax.axhline(0,color='#8395a1',lw=.8)
 for j,n in enumerate(models):
  if ai>=3 and j%2==0:continue
  if ai==0:y=extract(n,'cal')
  elif ai==1:y=np.exp(extract(n,'logrank'))
  elif ai==2:y=100*extract(n,'acc')
  else:
   k=['cal','logrank','slack'][ai-3];y=1000*(extract(n,k)-extract(models[j-1],k))
  ax.plot(x,y,color=palette[j//2],ls='--' if j%2==0 else '-',lw=1.9,marker='o' if j//2==0 else 's',ms=4,mfc='white' if j%2==0 else palette[j//2])
 ax.set_title(['Calibrated loss · nats','Geometric mean rank · lower is better','Top prediction correct · %','Δ calibrated loss','Δ log rank','Δ remaining loss'][ai],loc='left',fontsize=11,weight='bold',pad=8)
fig.text(.069,.835,'Dot attention',weight='bold',color=palette[0]);fig.text(.19,.835,'Radial attention',weight='bold',color=palette[1])
fig.text(.35,.835,'Dashed = ordinary training      Solid = teacher for the first 1,024 updates      Shading = both train on ordinary targets')
fig.text(.067,.084,'Bottom row shows teacher minus ordinary in millinats per token. Below zero favors the teacher. The two right panels sum to the left.',weight='bold')
fig.text(.067,.041,'Checkpoints are evenly spaced for readability. The remaining loss measures probability assignment at the observed rank and includes more than calibration.')
fig.savefig('trajectory.png',dpi=155)
