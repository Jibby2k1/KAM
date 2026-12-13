"""Plot only aggregate journal study tables produced by infer.py and mechanism.py."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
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
def template(n,title,subtitle):
    f=plt.figure(figsize=(15,9),facecolor=paper)
    put(f,.046,.949,'KAM    /    TRANSFER ON JOURNAL ABSTRACTS',12,teal,True)
    put(f,.954,.949,'JAN–MAR 2025     /     '+n+'  OF  03',11,text,True,'right')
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
def pooled(data,absolute):
    f=template('01','How much does each change improve prediction?',
        'Each blend averages probabilities from a neural model and a two-token count model. Both training variants use clamped inference.')
    groups=[
        ('A    Gain from blending','Positive favors the blend over the listed input.',
         [('count-ss','Signed vs count'),('neural-ss','Signed vs neural'),('count-cc','Clamped vs count'),('neural-cc','Clamped vs neural')]),
        ('B    Gain from signed training','Positive favors signed training. The last two rows measure changes in its gain.',
         [('neural','Neural alone'),('mixed','After blending'),('interaction','After − before'),('beyond-half','After − ½ before')])]
    for i,(heading,sub,labels) in enumerate(groups):
        x=.046+i*.468
        put(f,x,.74,heading,15,ink,True)
        put(f,x,.699,sub,10.4,text)
        ax=f.add_axes([x+.125,.283,.235,.38])
        lo,hi=0,0
        for row,(label,title) in enumerate(labels):
            y=3-row
            ax.text(-.045,y,title,ha='right',va='center',fontsize=11.5,
                    transform=ax.get_yaxis_transform(),color=ink)
            if row%2==0:ax.axhspan(y-.48,y+.48,color=tint,zorder=0)
            for a,offset,c,symbol in zip(arch,[.163,-.163],[teal,violet],['o','D']):
                mid,left,right=data[a+'-'+label]
                lo=min(lo,left);hi=max(hi,right)
                ax.plot([left,right],[y+offset]*2,color=c,lw=2.1,solid_capstyle='round')
                ax.scatter(mid,y+offset,s=59,color=c,marker=symbol,edgecolor='white',linewidth=.9,zorder=4)
                ax.text(1.055,y+offset,number(mid,1 if i==0 else 2),va='center',ha='left',
                        transform=ax.get_yaxis_transform(),size=11.6,color=c,weight='bold')
        pad=.065*(hi-lo)
        ax.set(xlim=(lo-pad,hi+pad),ylim=(-.5,3.5),yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(length=0,pad=6,labelsize=10.5)
        ax.grid(axis='x',lw=.8,color=line)
        ax.axvline(0,color=text,linewidth=1)
        ax.set_xlabel('Loss saved  ·  millinats per token',fontsize=11,labelpad=8)
    for x,c,symbol,label in [(.055,teal,'o','Dot'),(.121,violet,'D','Radial')]:
        f.add_artist(Line2D([x],[.162],marker=symbol,markersize=8,color=c,transform=f.transFigure))
        put(f,x+.012,.162,label,11,c,True)
    put(f,.23,.162,'Perplexity  /  lower is better',11,ink,True)
    def p(k):return ' / '.join(f'{absolute[a,k]:.2f}' for a in arch)
    put(f,.445,.162,f'Count   {absolute["dot","count"]:.2f}       Signed   {p("SS-C")}       Signed blend   {p("mixSS")}     (dot / radial)',11,text)
    finish(f,'joint','1,024 abstracts  ·  153,600 targets  ·  6 starts × 4 orders per scorer  ·  50,000 paired bootstrap draws with 44-test adjustment.',
           'Nominal 95% intervals hold the journal mix fixed, with only three months per journal. Scales differ. See the decision table for rank checks.')

def cell(f,x,y,width,value,limit,d=1):
    strength=min(abs(value)/limit,1.)
    hue=teal if value>=0 else orange
    rgb=np.array(to_rgb(hue))*strength+np.array(to_rgb('#F3F6F8'))*(1-strength)
    f.add_artist(plt.Rectangle((x-width/2,y-.030),width,.060,transform=f.transFigure,
                          facecolor=rgb,edgecolor='none',zorder=-1))
    put(f,x,y,number(value,d),11.7,'white' if strength>.61 else ink,True,'center')

def journals(data,rows):
    f=template('02','How consistent are the gains across journals?',
        'Each row averages 24 paired fits. Values are millinats saved per token. Green means lower loss and rust means higher loss.')
    lookup={};counts={}
    for r in rows:
        if r['scope']=='journal' and r['metric']=='cal':
            lookup[r['journal'],r['contrast']]=1000*float(r['estimate'])
            counts[r['journal']]=int(r['works'])
    assert len(counts)==6 and sum(counts.values())==1024
    names=sorted(counts,key=counts.get,reverse=True)
    for k,(m,l,h) in data.items():
        np.testing.assert_allclose(m,sum(counts[j]*lookup[j,k] for j in names)/1024,atol=1e-10,rtol=0)
        lookup['Pooled',k]=m
    counts['Pooled']=1024
    def row(j):
        return [min(lookup[j,a+'-count-'+v],lookup[j,a+'-neural-'+v]) for a in arch for v in ('ss','cc')]+[
                    lookup[j,a+'-'+v] for a in arch for v in ('neural','mixed')]
    rows=np.array([row(j) for j in [*names,'Pooled']])
    limits=[abs(rows[:,:4]).max(),abs(rows[:,4:]).max()]
    put(f,.046,.646,'Journal',11,text,True)
    put(f,.235,.646,'Works',11,text,True,'right')
    cols=[]
    for i,heading in enumerate(['Blend vs better input','Signed vs clamped training']):
        x=.262+.359*i
        put(f,x+.165,.741,heading,14,ink,True,'center')
        for j,a in enumerate(['Dot','Radial']):
            left=x+j*.169
            put(f,left+.081,.690,a,12,text,True,'center')
            rule(f,.671,left,left+.162)
            for k,name in enumerate([['Signed','Clamped'],['Neural','Blend']][i]):
                pos=left+.04+.082*k;cols.append(pos)
                put(f,pos,.646,name,10.5,text,False,'center')
    for j,name in enumerate([*names,'Pooled']):
        y=.594-.064*j-(.018 if j==6 else 0)
        put(f,.046,y,name,12,ink,j==6)
        put(f,.235,y,f'{counts[name]:,}',11.5,text,j==6,'right')
        for k,val in enumerate(rows[j]):cell(f,cols[k],y,.079,val,limits[k//4],1 if k<4 else 2)
    rule(f,.232)
    finish(f,'joint_journals',
           'Left compares each blend with its lower-loss input in that row. Right compares signed with clamped training before and after blending.',
           'Shade intensity scales separately in each half. The pooled row weights each work equally. Journal rows are descriptive, with no individual tests.')

def mechanism(data,rows):
    f=template('03','When does the count model dilute a difference?',
        'Compare the probabilities assigned to the correct token. Adding the same count probability preserves the sign of each neural gain or loss.')
    put(f,.046,.731,'A    Exact relationship',15,ink,True)
    put(f,.046,.69,'Two illustrative ratios between the neural probabilities',11,text)
    ax=f.add_axes([.094,.308,.324,.32])
    grid=np.linspace(-6,6,241)
    ax.axvspan(-6,0,color='#E4F3F0')
    ax.axvspan(0,6,color='#FAEEE5')
    for factor,color,style in [(2,ink,'-'),(16,violet,'--')]:
        a=np.log(factor)
        keep=(np.log(np.exp(a/2)+2**grid)-np.log(np.exp(-a/2)+2**grid))/a
        ax.plot(grid,100*keep,color=color,linewidth=2.8,ls=style,label=f'{factor}×')
    ax.axhline(50,ls=':',color=text,lw=1.1)
    ax.axvline(0,ls=':',color=text,lw=1.1)
    ax.scatter(0,50,color=ink,s=36,zorder=6)
    ax.set(xticks=[-6,-3,0,3,6],xticklabels=['1/64','1/8','1','8','64'],xlim=(-6,6),ylim=(0,100),
           yticks=[0,25,50,75,100],yticklabels=['0','25','50','75','100%'])
    ax.tick_params(length=0,pad=6,labelsize=11)
    ax.set_ylabel('Absolute loss difference retained',fontsize=11.6,labelpad=6)
    ax.set_xlabel('Count probability / neural geometric mean',fontsize=11.5,labelpad=9)
    ax.legend(loc='upper right',frameon=False,fontsize=11)
    ax.text(-5.7,10,'More than half',color=teal,weight='bold',size=11)
    ax.text(1.2,59,'Less than half',color=orange,weight='bold',size=11)
    put(f,.492,.731,'B    Observed contributions',15,ink,True)
    put(f,.492,.69,'Loss saved by signed training, in millinats per token',11,text)
    lut={(r['arch'],int(r['neural_sign']),int(r['count_side'])):r for r in rows}
    assert len(lut)==10
    cols=[.492,.587,.694,.774,.862,.949]
    for i,k in enumerate(['Signed','Count','Share','Neural','Blend','Kept']):
        put(f,cols[i],.631,k,11,text,True,'left' if i<2 else 'right')
    rule(f,.610,.492,.954)
    for j,a in enumerate(arch):
        y=.583-.209*j
        put(f,.492,y,a.capitalize(),11.5,ink,True)
        net=np.zeros(2)
        total=0
        for n,(i,k) in enumerate([(1,-1),(-1,-1),(1,1),(-1,1),(0,0)]):
            r=lut[a,i,k]
            u,v=1000*float(r['neural']),1000*float(r['mixed'])
            net+=[u,v]
            total+=float(r['share'])
            np.testing.assert_allclose(v-.5*u,1000*float(r['residual']),atol=1e-9,rtol=0)
            if i==0:
                assert abs(float(r['residual']))<1e-10
                continue
            kept=float(r['retained'])
            assert (kept-.5)*k < 0
            values=['Helped' if i==1 else 'Hurt','Below' if k<0 else 'Above',
                    f"{100*float(r['share']):.1f}%",number(u,1),number(v,1),f"{100*kept:.1f}%"]
            for m,val in enumerate(values):
                c=(teal if i==1 else orange) if m in (0,3,4) else text
                put(f,cols[m],y-.038*(n+1),val,11.3,c,m in (3,4),'left' if m<2 else 'right')
        np.testing.assert_allclose(total,1,atol=1e-12)
        np.testing.assert_allclose(net,[data[a+'-neural'][0],data[a+'-mixed'][0]],rtol=0,atol=1e-10)
        put(f,.949,y,'Net   '+number(net[0])+'   →   '+number(net[1]),11,ink,True,'right')
        if j==0:rule(f,y-.18,.492,.954)
    put(f,.492,.167,'Below and above refer to the geometric mean of the two neural probabilities.',10.4,text)
    finish(f,'joint_mechanism',
           'Share counts target–fit observations. Neural and blend contributions divide by all observations. Kept compares summed absolute differences within a row.',
           'Exact ties and threshold cases enter the net totals only. This analysis requires knowing the correct token, so it cannot choose a predictor in advance.')

def run():
    data={r['contrast']:1000*np.array([float(r[k]) for k in ['estimate','lo','hi']])
          for r in read('tests') if r['metric']=='cal'}
    assert len(data)==16 and all(np.isfinite(v).all() for v in data.values())
    absolute={(r['arch'],r['variant']):float(r['ppl']) for r in read('scores')}
    assert len(absolute)==10
    for a in arch:
        c,s,b,m,h=[np.log(absolute[a,v])*1000 for v in ('count','SS-C','CC-C','mixSS','mixCC')]
        for label,val in [('count-ss',c-m),('count-cc',c-h),('neural-ss',s-m),('neural-cc',b-h),
                          ('neural',b-s),('mixed',h-m),('interaction',(h-m)-(b-s)),
                          ('beyond-half',(h-m)-(b-s)/2)]:
            np.testing.assert_allclose(val,data[a+'-'+label][0],atol=1e-8,rtol=0)
    pooled(data,absolute)
    journals(data,read('strata'))
    mechanism(data,read('attribution'))

if __name__=='__main__':run()
