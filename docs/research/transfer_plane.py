"""Compare both parent gains, without treating the two discovery panels as holdouts."""
from receiver_figures import read, OUT, plt, np, head, note, ink, mute, blue, teal, rust, gray
from math import log

def draw():
    old = read('SUPPORT_SPLIT')['scores']
    report = read('SPLIT_CONFIRM')
    gains = report['primary']
    sources = ['APNIC','DataCite','SRON']
    colors = [mute,blue,teal]
    points, levels = [], []
    for source in ('apnic','datacite'):
        p=old[source]['ppl']
        vals=[p[k] for k in ('000','111','010')]
        levels.append(vals)
        points.append([1000*log(v/vals[2]) for v in vals[:2]])
    sron=report['levels']['all']
    vals=[sron[k]['perplexity'] for k in ('stock','full','full_stock')]
    levels.append(vals)
    points.append([1000*gains[k]['mean'] for k in ('stock','full')])
    assert np.allclose(points[-1], [1000*log(v/vals[2]) for v in vals[:2]])
    bounds=np.array([gains[k]['interval'] for k in ('stock','full')])*1e3
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,6.2),gridspec_kw={'width_ratios':[1,1.08]})
    fig.subplots_adjust(top=.71,bottom=.223,left=.088,right=.967,wspace=.30)
    head(fig,'Can we keep the stronger part of each reader?',
         'APNIC and DataCite suggested the combination. SRON tested it once with frozen weights.')
    a.set_title('Two gains from the same change',loc='left',pad=14,fontsize=12)
    b.set_title('Perplexity by publisher   /   lower is better',loc='left',pad=14,fontsize=12)
    top=max(80,10*np.ceil((max(bounds.max(),np.max(points))+8)/10))
    low=min(-10,10*np.floor((min(bounds.min(),np.min(points))-5)/10))
    a.set(xlim=(low,top),ylim=(low,top))
    a.fill_between([0,top],0,top,color='#e6f5f0')
    a.axvline(0,c=ink,lw=1)
    a.axhline(0,c=ink,lw=1)
    a.plot([0,top],[0,top],ls=':',color=gray,lw=1.25)
    a.text(3,top-.06*(top-low),'Improves on both parents',color=teal,size=10.1,va='center',weight='bold')
    a.grid(alpha=.15)
    a.set_xlabel('Gain over stock copying',labelpad=6)
    a.set_ylabel('Gain over constrained reader',labelpad=6)
    for j,((x,y),color) in enumerate(zip(points,colors)):
        if j==2:
            xx,yy=np.abs(bounds-np.array([[x],[y]]))
            a.errorbar(x,y,xerr=xx[:,None],yerr=yy[:,None],lw=2,capsize=4,c=color,zorder=4)
        a.scatter([x],[y],c=color,s=80 if j==2 else 58,marker='D' if j==2 else 'o',ec='white',lw=1.2,zorder=5)
        dx,dy=[(-9,6),(7,8),(10,-17)][j]
        a.annotate(sources[j],(x,y),xytext=(dx,dy),textcoords='offset points',color=color,
                   fontsize=10,ha='right' if dx<0 else 'left',weight='bold')
    base=np.array(levels)
    b.set_yticks([0,1,2],['APNIC','DataCite','SRON'])
    b.set_ylim(2.46,-.49)
    b.set_facecolor('white')
    b.grid(axis='x',alpha=.14)
    b.axhspan(1.52,2.46,fc='#eff7f6')
    for j,(c,marker,label) in enumerate(zip((mute,blue,teal),('o','s','D'),('Stock','Constrained','Combined'))):
        y=np.arange(3)+(j-1)*.24
        b.scatter(base[:,j],y,color=c,s=42,marker=marker,label=label)
        for x,z in zip(base[:,j],y):
            b.annotate(f'{x:.2f}',(x,z),xytext=(7,0),textcoords='offset points',color=c,va='center',size=9.8,weight='bold')
    span=np.ptp(base)
    b.set_xlim(np.min(base)-span*.10,np.max(base)+span*.28)
    b.legend(loc='upper center',bbox_to_anchor=(.49,-.135),frameon=False,ncol=3,fontsize=9.5,handletextpad=.28,columnspacing=1.1)
    note(fig,"Gains in millinats per token. SRON bars show separate paired 95% intervals by publication date, conditional on the three seeds.")
    fig.savefig(OUT/'transfer-plane.png')
    plt.close(fig)
if __name__ == '__main__':
    draw()
