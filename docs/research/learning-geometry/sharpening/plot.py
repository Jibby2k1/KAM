from pathlib import Path
import json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
data=json.loads((root/'scores.json').read_bytes())['panels']
fig,axs=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
fig.subplots_adjust(left=.17,right=.97,top=.72,bottom=.24,wspace=.15)
for ax,field,title in zip(axs,['loss','loss_vs_scale'],['Compared with self','Compared with sharpened self']):
    ax.set_title(title,loc='left',weight='bold')
    ax.axvline(0,color='#697781',lw=1)
    for i,p in enumerate(['diagnostic','apnic','datacite']):
        d=data['32_'+p]['arms']['affine_scaled'][field]
        c='#157670' if d['mean']<0 else '#ba5023'
        ax.plot(d['interval'],[i,i],lw=2,color=c)
        ax.scatter(d['mean'],i,color=c,s=50)
    ax.set_yticks([0,1,2],['Web','APNIC','DataCite'])
    ax.set_ylim(2.45,-.45)
    ax.spines[['left','right','top']].set_visible(False)
    ax.tick_params(axis='y',length=0)
fig.text(.045,.89,'Affine correction plus sharpening loses to sharpening self alone',size=15,weight='bold')
fig.text(.045,.05,'Total loss difference in millinats per target at step 32. Positive means worse. Lines show paired 95% intervals.',size=10)
fig.savefig(root/'scale.png',dpi=140)
