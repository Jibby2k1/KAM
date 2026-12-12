import numpy as np, matplotlib.pyplot as plt,json
from matplotlib.patches import Rectangle
from pathlib import Path
P=Path(__file__).parent
D=json.loads((P/'metrics.json').read_text())
fig=plt.figure(figsize=(13,7.6),layout='constrained')
gs=fig.add_gridspec(3,6,height_ratios=[1,1,1.25])
steps=[0,32,128,256,512]
axes=[]
for i,opt in enumerate(['sgd','adam']):
    surface=np.load(P/(opt+'.npy'))
    x=np.linspace(-2.5,2.5,81)
    for j,z in enumerate([*surface,np.outer(x,x)+.6]):
        a=fig.add_subplot(gs[i,j])
        axes.append(a)
        im=a.imshow(z.T,origin='lower',extent=(-2.53,2.53,-2.53,2.53),vmin=-6,vmax=6,cmap='RdBu_r')
        for u in [-1.5,.5]:
            for v in [-1.5,.5]:a.add_patch(Rectangle((u,v),1,1,fill=False,color='#272e38',lw=.8))
        if i==0:a.set_title(f'{steps[j]} updates' if j<5 else 'Bayes target')
        a.set_xticks([-2,0,2] if i else [])
        a.set_yticks([-2,0,2] if not j else [])
        if not j:a.set_ylabel(opt.upper()+'    y')
        if i:a.set_xlabel('x')
fig.colorbar(im,ax=axes,shrink=.9,label='Mean log odds at h = +1',extend='both')
for k,name in enumerate(['native','outer','stretch']):
    a=fig.add_subplot(gs[2,2*k:2*k+2])
    a.axhspan(.75,1.25,color='#e5f3ea')
    a.axhline(1,color='#456955',lw=.9,ls='--')
    for i,opt in enumerate(['sgd','adam']):
        seq=D['bind-'+opt+'-'+name]
        a.errorbar(np.arange(5)+.035*(2*i-1),[r['means']['query'][1] for r in seq],
            yerr=[1.96*r['ratio_se'] for r in seq],color=['#156798','#bb4617'][i],
            marker=['o','s'][i],ms=4,capsize=3,label=opt.upper())
    a.set_title(['Training range','Both magnitudes larger','Same product, 4x and y/4'][k])
    a.set_xticks(range(5),steps)
    a.set_xlabel('Training updates')
    a.set_ylim(-.05,1.32)
    if k==0:a.set_ylabel('Mean interaction ratio')
    if k==2:a.legend(frameon=False,loc='upper left',ncol=2)
    a.spines[['top','right']].set_visible(False)
fig.suptitle('How the query learns the product of two continuous inputs',fontsize=17,fontweight='bold')
fig.savefig(P/'surface.png',dpi=165)
