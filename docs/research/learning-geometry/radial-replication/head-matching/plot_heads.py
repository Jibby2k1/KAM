"""Plot only aggregate head matching tables produced by infer.py."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

base=Path(__file__).resolve().parent
def read(name):
    with (base/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))

ink='#132941'; text='#435771'; teal='#00756C'; violet='#6942A6'; orange='#AE4518'
line='#DCE4EA'; tint='#F1F5F8'; paper='white'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,
    'axes.labelcolor':text,'xtick.color':text,'ytick.color':text,'axes.edgecolor':line,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
    'axes.spines.bottom':False,'axes.unicode_minus':True,'mathtext.fontset':'dejavusans'})
arch=('dot','radial')
def put(f,x,y,s,size=12,color=ink,bold=False,align='left',**kw):
    return f.text(x,y,s,ha=align,va='center',size=size,color=color,
                  weight='bold' if bold else 'regular',**kw)
def rule(f,y,x=.046,r=.954,c=line):
    f.add_artist(Line2D([x,r],[y,y],color=c,linewidth=1,transform=f.transFigure))
def template(n,title,subtitle):
    f=plt.figure(figsize=(15,9),facecolor=paper)
    put(f,.046,.949,'KAM    /    GEOMETRY OF RETRIEVAL',12,teal,True)
    put(f,.954,.949,'PNNL REPORTS     /     '+n+'  OF  02',11,text,True,'right')
    rule(f,.92)
    put(f,.046,.864,title,25,ink,True)
    put(f,.046,.807,subtitle,13,text)
    return f
def finish(f,name,first,second):
    rule(f,.132)
    put(f,.046,.094,first,11,text)
    put(f,.046,.055,second,11,text)
    f.savefig(base/(name+'.png'),dpi=174,facecolor=paper)
    plt.close(f)
def number(x,d=2):
    return f'{x:+.{d}f}'.replace('-','−')

def geometry():
    rows={(r['arch'],int(r['layer'])):r for r in read('geometry')}
    assert len(rows)==4
    f=template('02','How do we separate distance from direction?',
        'Swapping older values shifts the output of a head. We match these shifts in 192 dimensions, after projection and before residual addition.')
    annotations=[
        ('1    Exchange older values','Keep each head’s original direction and length.'),
        ('2    Match lengths','Shorten the larger shift to match the smaller.'),
        ('3    Scramble coordinates','Preserve both lengths and the angle between them.')]
    for i,(title,subtitle) in enumerate(annotations):
        x=.046+.31*i
        put(f,x,.735,title,14,ink,True)
        put(f,x,.693,subtitle,10.6,text)
        ax=f.add_axes([x,.442,.283,.224])
        ax.set_aspect('equal')
        ax.set(xlim=(-1.15,1.5),ylim=(-.21,1.12))
        ax.axis('off')
        center=np.array([0.,0.])
        angles=np.deg2rad([23,105])
        orig=np.c_[np.cos(angles),np.sin(angles)]*np.array([1.48,.79])[:,None]
        matched=orig/np.linalg.norm(orig,axis=1)[:,None]*.79
        # The sketch uses the same signed permutation in two dimensions.
        shown=[orig,matched,matched[:,::-1]] [i]
        if i==2:shown=shown*np.array([-1.,1.])
        ghost=orig if i==1 else matched
        if i:
            for point in ghost:
                ax.plot([0,point[0]],[0,point[1]],ls='--',color='#A5B5C4',lw=2)
                ax.scatter(*point,s=36,fc='white',ec='#A5B5C4',zorder=3)
        for point,c in zip(shown,[teal,violet]):
            ax.annotate('',xy=point,xytext=center,arrowprops=dict(arrowstyle='-|>',lw=3.4,color=c,
                        shrinkA=0,shrinkB=0,mutation_scale=19),zorder=4)
        ax.scatter(*center,color=ink,s=36,zorder=5)
    put(f,.046,.417,'Illustration only',11,text,True)
    put(f,.203,.417,'Least local',11.5,teal,True)
    put(f,.335,.417,'Most local',11.5,violet,True)
    put(f,.467,.417,'Dashed lines show the preceding step. Each query has its own matched length.',11,text)
    rule(f,.39)
    pos=[.046,.239,.368,.491,.625,.763,.933]
    for j,label in enumerate(['Measured shifts','Least local','Most local','Matched','Least kept','Most kept','Mean cosine']):
        put(f,pos[j],.359,label,11.5,[ink,teal,violet,ink,teal,violet,ink][j],True,'right' if j else 'left')
    for i,(a,l) in enumerate((a,l) for l in [1,2] for a in arch):
        r=rows[a,l]
        u,v,w,p,q,c=[float(r[k]) for k in ['raw_least','raw_most','common','retained_least','retained_most','cosine_active']]
        np.testing.assert_allclose([p,q],[w/u,w/v],rtol=0,atol=1e-12)
        y=.317-i*.043
        if l==2:
            f.add_artist(plt.Rectangle((.04,y-.020),.92,.041,transform=f.transFigure,facecolor=tint,edgecolor='none',zorder=-1))
        for j,value in enumerate([f'{a.capitalize()}   /   layer {l}',f'{u:.3f}',f'{v:.3f}',f'{w:.3f}',
                                  f'{p:.1%}',f'{q:.1%}',number(c,3)]):
            put(f,pos[j],y,value,12,[ink,teal,violet,ink,teal,violet,ink][j],l==2,'right' if j else 'left')
    finish(f,'geometry','Lengths are means of Euclidean distances over all queries. Percentages compare total matched length with total original length in each head.',
           'Mean cosine uses queries where both lengths exceed 10⁻¹⁰. A single signed permutation is shared across heads and fits. These summaries are descriptive.')

def heads():
    d={r['contrast']:1000*np.array([float(r[k]) for k in ['estimate','lo','hi']])
       for r in read('tests') if r['metric']=='cal'}
    assert len(d)==68 and all(np.isfinite(x).all() for x in d.values())
    for a in arch:
        get=lambda k:d[a+'-2-'+k][0]
        for k in ('raw','matched','sham','suppress'):
            np.testing.assert_allclose(get(k+'-gap'),get(k+'-least')-get(k+'-most'),atol=1e-9,rtol=0)
        np.testing.assert_allclose(get('specificity'),get('matched-gap')-get('sham-gap'),atol=1e-9,rtol=0)
        assert get('raw-gap')>0>get('matched-gap') and get('suppress-gap')>0
    f=template('01','Matching edit lengths shrinks the gap between heads',
        'Layer 2   /   The least-local head attends least to the latest three tokens. Removing older keys from this head hurts the model more.')
    panels=[
        ('A    Size','Swap older values between reports.\nCompare the gap before and after matching.',
         [('raw-gap','Raw gap'),('matched-gap','Matched gap'),('attenuation','Reduction')],(-22,117),[0,50,100],
         'The original gap falls by about 70\nmillinats in both models.'),
        ('B    Direction','Scramble both matched shifts, preserving\ntheir lengths and the angle between them.',
         [('matched-gap','Matched gap'),('sham-gap','Scrambled gap'),('specificity','Difference')],(-20,9),[-15,-5,0,5],
         'Neither model shows a clear difference\nbetween matched and scrambled gaps.'),
        ('C    Benefit','Remove older keys and redistribute their\nweight over the three most recent tokens.',
         [('suppress-least','Least local'),('suppress-most','Most local'),('suppress-gap','Gap')],(-9,123),[0,50,100],
         'Removing older keys hurts both heads,\nespecially the least-local one.')]
    for i,(title,sub,labels,limits,ticks,message) in enumerate(panels):
        x=.045+.311*i
        put(f,x,.735,title,15,ink,True)
        put(f,x,.678,sub,11.1,text,linespacing=1.44)
        ax=f.add_axes([x+.101,.338,.142,.269])
        for j,(key,label) in enumerate(labels):
            y=2-j
            if j!=1:ax.axhspan(y-.47,y+.47,color=tint,zorder=0)
            ax.text(-.063,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),
                    fontsize=10.8,color=ink)
            for a,dy,c,marker in zip(arch,[.179,-.179],[teal,violet],['o','D']):
                m,lo,hi=d[a+'-2-'+key]
                ax.plot([lo,hi],[y+dy]*2,color=c,lw=2.2,solid_capstyle='round')
                ax.scatter(m,y+dy,color=c,s=58,marker=marker,ec='white',lw=.9,zorder=4)
                ax.text(1.056,y+dy,number(m,1),ha='left',va='center',transform=ax.get_yaxis_transform(),
                        weight='bold',size=10.8,color=c)
                assert limits[0]<lo<hi<limits[1]
        ax.set(xlim=limits,ylim=(-.5,2.5),xticks=ticks,yticks=[])
        ax.tick_params(length=0,pad=5,labelsize=10.4)
        ax.grid(axis='x',color=line,lw=.85)
        ax.axvline(0,color=text,lw=1)
        put(f,x,.248,message,11.5,ink,True,linespacing=1.4)
    for x,c,symbol,label in [(.052,teal,'o','Dot'),(.12,violet,'D','Radial')]:
        f.add_artist(Line2D([x],[.171],marker=symbol,markersize=8,color=c,transform=f.transFigure))
        put(f,x+.012,.171,label,11,c,True)
    put(f,.216,.171,'Cost = increase in loss, in millinats per token. Gap = least-local cost minus most-local cost. Panel scales differ.',11,text)
    finish(f,'heads','1,024 previously studied reports  ·  512 exchange pairs  ·  6 starts × 4 orders  ·  50,000 paired bootstrap draws  ·  95% intervals adjusted for 136 tests.',
           'Older keys start three positions back. The center panel subtracts the scrambled gap from the matched gap. Results apply to one fixed scrambling rule.')

if __name__=='__main__':
    heads()
    geometry()
