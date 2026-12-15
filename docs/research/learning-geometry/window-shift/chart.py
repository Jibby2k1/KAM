import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

def read(name):
    with open(name+'.csv') as f:
        return {r['panel']:r for r in csv.DictReader(f)}

panels=['wire','bill','abstract','kube']
names=['Reuters','BillSum','Europe PMC','Kubernetes']
s,t,z=map(read,['summary','splits','zero'])
ink='#18324a'
bg='#faf9f5'
red='#bb5126'
blue='#137579'
def setup(title,sub):
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    fig.patch.set_facecolor(bg)
    fig.subplots_adjust(left=.13,right=.96,top=.685,bottom=.24,wspace=.26)
    fig.text(.035,.885,title,weight='bold',fontsize=20,color=ink)
    fig.text(.036,.795,sub,fontsize=11,color=ink)
    for j,a in enumerate(ax):
        a.set_facecolor(bg)
        a.spines[:].set_visible(False)
        a.set_yticks([3,2,1,0],names if j==0 else [])
        a.tick_params(length=0,pad=6,colors=ink)
        a.set_ylim(-.55,3.55)
    return fig,ax

fig,(a,b)=setup('How often did changing the weights help?', 'Each passage has 150 predictions. We averaged loss changes over 16 starts, two orientations and four edits.')
a.set_title('Passages with lower loss',color=ink,loc='left',weight='bold',fontsize=12)
b.set_title('Average loss change in millinats per token',color=ink,loc='left',weight='bold',fontsize=12)
a.set_xlim(0,1)
a.xaxis.set_major_formatter(PercentFormatter(1,0))
a.axvline(.5,ls=':',color='#8a918f')
b.axvline(0,ls=':',color='#8a918f')
for y,p in zip(range(3,-1,-1),panels):
    r=s[p]
    v=float(r['fraction'])
    a.barh(y,v,color=blue,height=.50)
    a.text(v-.02,y,r['helped']+' / '+r['n'],color='white',ha='right',va='center',weight='bold',size=9)
    for k,h,color,marker in [(float(r['mean']),.12,blue,'o'),(float(z[p]['off']),-.12,red,'s')]:
        b.plot([0,k],[y+h]*2,color=color,lw=2)
        b.plot(k,y+h,marker,color=color)
        b.text(k+np.sign(k)*.22,y+h,f'{k:+.2f}',va='center',ha='left' if k>0 else 'right',color=color,fontsize=10)
b.set_xlim(-5.9,6.1)
fig.text(.035,.103,'●   Replace one layer’s correction',color=blue,weight='bold')
fig.text(.38,.103,'■   Turn both corrections off',color=red,weight='bold')
fig.text(.71,.103,'Negative values favor the edit.',color=ink)
fig.text(.035,.041,'The bars at left refer only to the one-layer edits. All comparisons use the same frozen original model for each fit.',color=ink,fontsize=10)
fig.savefig('window-shift.png',dpi=165)

fig,(a,b)=setup('When does knowing the passage help?', 'Choose whether to switch using eight fits. Measure the saving on the other eight. Reverse the roles and average.')
a.set_title('Saving over a single choice for the sample',loc='left',weight='bold',color=ink,fontsize=12)
b.set_title('Where the opportunity went',loc='left',weight='bold',color=ink,fontsize=12)
a.axvline(0,ls=':',color='#8a918f')
for y,p in zip(range(3,-1,-1),panels):
    r=t[p]
    lo,hi,med,oracle,cost=[float(r[k]) for k in ('min_avg','max_avg','median','oracle','regret')]
    a.plot([lo,hi],[y,y],color=ink,lw=2)
    a.plot(med,y,'o',color=ink)
    b.barh(y+.13,oracle,height=.22,color=blue)
    b.barh(y-.13,cost,height=.22,color=red)
a.set_xlim(-.2,.49)
fig.text(.035,.099,'Range and median across 6,435 splits',weight='bold',color=ink)
fig.text(.476,.099,'Perfect choices',weight='bold',color=blue)
fig.text(.67,.099,'Cost of choosing wrongly',weight='bold',color=red)
fig.text(.035,.039,'Units are millinats per token. Ranges describe the same 16 starts repartitioned. All choices use answer labels.',color=ink,fontsize=10)
fig.savefig('window-choice.png',dpi=165)
