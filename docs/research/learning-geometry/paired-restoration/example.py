"""Plot a synthetic example only. Numbers match Restore.exampleLoss."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
mpl.rcParams['svg.fonttype']='none'
mpl.rcParams['svg.hashsalt']='Restore.exampleLoss'
d,k,v,b=12,9,10,2
a=d-k
c=d-v
r=k-b
s=v-b
pk=(a+s)/2
pv=(c+r)/2
assert (a,c,s,r,pk,pv)==(3,2,8,7,5.5,4.5)
fig,ax=plt.subplots(figsize=(10,4.1))
fig.subplots_adjust(left=.205,right=.955,top=.72,bottom=.185)
ink='#1a3041'
blue='#175da1';orange='#b54726'
fig.text(.04,.87,'Restoring the same information in a different order',color=ink,fontsize=18,weight='bold')
fig.text(.04,.776,'Illustrative losses    •    Donor 12      Keys only 9      Values only 10      Both 2',color=ink,fontsize=11)
def draw(y,segments):
 x=0
 for label,width,colour in segments:
  ax.barh(y,width,left=x,height=.62,color=colour)
  ax.text(x+width/2,y,f'{label}  {width:g}',ha='center',va='center',color='white',size=12,weight='bold')
  x+=width
 assert x==d-b
draw(2,[('Keys',a,blue),('Values',r,orange)])
draw(1,[('Values',c,orange),('Keys',s,blue)])
draw(0,[('Keys',pk,blue),('Values',pv,orange)])
ax.set_yticks([2,1,0],['Keys first','Values first','Shapley average'])
ax.set_xlim(0,10)
ax.set_xticks([])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,colors=ink,labelsize=11,pad=12)
fig.text(.04,.07,'Both paths save 10 loss units. Whichever component comes second gets all 5 units of interaction.',color=ink,size=11)
fig.savefig(Path(__file__).with_name('example.svg'),metadata={'Date':None})
fig.savefig(Path(__file__).with_name('example.png'),dpi=120)
