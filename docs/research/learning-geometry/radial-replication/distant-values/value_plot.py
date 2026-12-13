import csv
import matplotlib.pyplot as plt
import numpy as np
def read(n):return list(csv.DictReader(open(n+'.csv')))
m=read('mass')
data={r['contrast']:r for r in read('tests') if r['metric']=='cal'}
assert len(data)==40 and len(m)==16
colors=['#007570','#c65628']
labels=['Layer 1 · Least local','Layer 1 · Most local','Layer 2 · Least local','Layer 2 · Most local']
fig,ax=plt.subplots(1,3,figsize=(13,5.6),gridspec_kw={'width_ratios':[.95,1.1,1]})
fig.subplots_adjust(left=.145,right=.98,top=.73,bottom=.245,wspace=.32)
fig.text(.035,.908,'Does the model use what it reads at a distance?',size=19,color='#192e46',weight='bold')
fig.text(.035,.815,'PNNL   /   512 report pairs   /   24 fits per scorer   /   Head order fixed on development data',size=11)
def draw(a,key,y,c):
 r=data[key]
 x,l,h=[float(r[k])*1000 for k in ('estimate','lo','hi')]
 a.errorbar(x,y,xerr=[[x-l],[h-x]],fmt='o',color=c,ms=5,lw=1.7,capsize=3)
for i,name in enumerate(['dot','radial']):
 c=colors[i]
 for l in ('1','2'):
  for h,rank in enumerate(('least','most')):
   key='remote-'+rank
   v,=[float(r['mass']) for r in m if r['arch']==name and r['layer']==l and r['intervention']==key]
   y=2*(int(l)-1)+h+.25*(i-.5)
   ax[0].barh(y,100*v,height=.21,color=c)
   draw(ax[1],name+'-'+l+'-'+key,y,c)
  draw(ax[2],name+'-'+l+'-suppress',2*(int(l)-1)+.5+.25*(i-.5),c)
for j,(a,title) in enumerate(zip(ax,['Distant attention (%)','Swap distant values','Remove distant keys'])):
 a.set_title(title,loc='left',weight='bold',size=12)
 a.set_ylim(3.6,-.6)
 a.set_yticks(range(4),labels if j==0 else ['']*4)
 if j==2:a.set_yticks([.5,2.5],['L1','L2'])
 a.tick_params(axis='y',length=0)
 a.spines[['right','left','top']].set_visible(False)
 a.grid(axis='x',alpha=.12)
 a.axhline(1.5,lw=.7,color='#9dafb5')
 if j:
  a.axvline(0,color='#8992a3',ls='--',lw=1)
  a.set_xlabel('Loss increase (millinats)')
 else:a.set_xlabel('Weight on older tokens')
fig.text(.04,.105,'● Dot',color=colors[0],weight='bold')
fig.text(.12,.105,'● Radial',color=colors[1],weight='bold')
fig.text(.24,.105,'The swap changes one head. Removal restricts every head of one layer to three recent positions.',size=10)
fig.text(.04,.045,'Positive costs favor intact predictions. Intervals adjust across 80 comparisons. The panels use different horizontal scales.',size=10)
fig.savefig('values.png',dpi=165)
