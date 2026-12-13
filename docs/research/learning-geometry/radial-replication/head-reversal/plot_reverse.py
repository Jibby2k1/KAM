"""Plot only aggregate reversal tables produced by infer.py."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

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
def template(title,subtitle):
    f=plt.figure(figsize=(15,9),facecolor=paper)
    put(f,.046,.949,'KAM    /    GEOMETRY OF RETRIEVAL',12,teal,True)
    put(f,.954,.949,'PNNL REPORTS     /     REVERSAL TEST',11,text,True,'right')
    rule(f,.92)
    put(f,.046,.864,title,25,ink,True)
    put(f,.046,.807,subtitle,13,text)
    return f
def finish(f,name,first,second):
    rule(f,.121)
    put(f,.046,.094,first,11,text)
    put(f,.046,.055,second,11,text)
    f.savefig(base/(name+'.png'),dpi=174,facecolor=paper)
    plt.close(f)
def number(x,d=2):
    return f'{x:+.{d}f}'.replace('-','−')

def parse(rows):
    d={r['contrast']:np.array([float(r[k]) for k in ('estimate','lo','hi')])*1000
       for r in rows if r['metric']=='cal'}
    assert len(d)==68 and np.isfinite(list(d.values())).all()
    v={}
    for a in arch:
        for layer in (1,2):
            def get(k):return d[f'{a}-{layer}-{k}']
            gaps=[]
            for edit in ['matched','reverse']:
                gaps.append(get(edit+'-least')[0]-get(edit+'-most')[0])
            odd=get('odd-gap')
            even=get('even-gap')
            np.testing.assert_allclose(gaps,[even[0]+odd[0],even[0]-odd[0]],rtol=0,atol=1e-9)
            for k in ['odd','even']:
                np.testing.assert_allclose(get(k+'-gap')[0],get(k+'-least')[0]-get(k+'-most')[0],rtol=0,atol=1e-9)
            v[a,layer]=(*gaps,odd,even)
    return v


def diagram(f):
    ax=f.add_axes([.044,.627,.374,.142])
    ax.set(xlim=(-1.4,1.4),ylim=(-.65,.64))
    ax.axis('off')
    for side,label,color in [(-1,'Reverse',violet),(1,'Matched',teal)]:
        ax.annotate('',xy=(side,.02),xytext=(0,.02),
                    arrowprops=dict(arrowstyle='-|>',lw=3.4,color=color,shrinkA=0,shrinkB=0,mutation_scale=21))
        ax.text(side,.37,label,fontsize=13,ha='center',va='center',weight='bold',color=color)
        ax.text(side,-.32,'−d' if side<0 else '+d',fontsize=13,ha='center',va='center',color=color)
    ax.scatter([0],[.02],color=ink,s=60,zorder=5)
    ax.text(0,.37,'Original',fontsize=12,ha='center',va='center',weight='bold')
    ax.text(0,-.32,'0',fontsize=13,ha='center',va='center')
    put(f,.455,.738,'The same distance in opposite directions',14,ink,True)
    put(f,.455,.680,'Swapping older values shifts each head’s output. We shorten the longer\nshift to match the shorter one, then test each shift and its reflection.',12,text,linespacing=1.45)
    rule(f,.616)


def draw(v):
    f=template('What changes when the exchange runs in reverse?',
        'The gap is the loss increase in the least-local head minus the increase in the most-local head, in millinats per token.')
    diagram(f)
    put(f,.046,.568,'Observed gap',14,ink,True)
    put(f,.223,.568,'Matched',11,teal,True,'center')
    put(f,.311,.568,'Reverse',11,violet,True,'center')
    put(f,.396,.568,'Odd    /    changes sign',14,ink,True)
    put(f,.698,.568,'Even    /    stays fixed',14,ink,True)
    put(f,.046,.523,'Positive means the least-local head lost more.',11,text)
    put(f,.396,.523,'½ × (matched − reverse)',11,text)
    put(f,.698,.523,'½ × (matched + reverse)',11,text)
    rule(f,.493)
    for layer in (1,2):
        y=.376-.17*(layer-1)
        put(f,.046,y+.051,'Layer '+str(layer),11.4,ink,True)
        for a,k in zip(arch,[1,-1]):
            yy=y+.051+.0255*k
            put(f,.126,yy,a.capitalize(),11.2,text)
            for x,c,val in zip([.223,.311],[teal,violet],v[a,layer][:2]):
                put(f,x,yy,number(val),12,c,True,'center')
        extent=max(abs(value) for a in arch for ci in v[a,layer][2:] for value in ci)
        assert extent>0
        lim=extent*1.10
        ticks=MaxNLocator(4,symmetric=True).tick_values(-lim,lim)
        ticks=ticks[np.abs(ticks)<lim*1.001]
        for effect,x,c,marker in [(2,.396,'#285B8F','o'),(3,.698,orange,'D')]:
            ax=f.add_axes([x,y,.188,.102])
            ax.set(ylim=(-1,1),yticks=[],xticks=ticks,xlim=(-lim,lim),facecolor=tint)
            ax.grid(axis='x',color=line,linewidth=.8)
            ax.axvline(0,color=text,lw=1)
            ax.tick_params(length=0,pad=5,labelsize=10.1)
            for a,k in zip(arch,[1,-1]):
                mid,lo,hi=v[a,layer][effect]
                assert lo<=hi
                ax.plot([lo,hi],[k*.5]*2,lw=2.4,color=c,solid_capstyle='round')
                ax.scatter([mid],[k*.5],s=67,marker=marker,edgecolor='white',lw=1.05,c=c,zorder=4)
                ax.text(1.07,k*.5,number(mid),ha='left',va='center',fontsize=12,weight='bold',
                        transform=ax.get_yaxis_transform(),color=c)
    put(f,.046,.149,'Only dot shows a clear odd gap in layer 2. Neither scorer shows a clear even gap.',11.6,ink,True)
    finish(f,'reverse','The matched gap equals odd plus even. Scales differ by layer. Paired 95% intervals use 50,000 bootstrap draws and adjust for 136 tests.',
           '1,024 previously studied reports  ·  512 fixed pairs  ·  6 starts × 4 orders. These components describe a finite edit. Neither measures a derivative directly.')


if __name__=='__main__':draw(parse(read('tests')))
