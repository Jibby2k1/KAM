import csv,json,numpy as np,matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
rows=list(csv.DictReader(open('savings.csv')))
steps=[0,32,128,512,1024,1536,2048]
data={}
for panel in ['grants','meetings']:
 for k in ['cal','logrank']:
  frames=[]
  for j in steps:
   x=np.full((6,4),np.nan)
   for row in rows:
    if row['panel']==panel and int(row['step'])==j:
     x[int(row['seed'])-49201,int(row['order'])]=1000*float(row[k])
   assert np.isfinite(x).all()
   frames.append(x.tolist())
  data[panel+'_'+k]=frames
fig,axs=plt.subplots(1,2,figsize=(11.5,7))
ink='#112e41'
fig.subplots_adjust(top=.76,bottom=.18,left=.11,right=.97,wspace=.3)
fig.text(.055,.91,'Same training text, different paths',color=ink,weight='bold',fontsize=22)
fig.text(.055,.846,'Loss saved by radial attention per token   ·   Final step   ·   Millinats',color=ink,fontsize=13)
scale=max(abs(np.array(data[k+'_cal'][-1])).max() for k in ('grants','meetings')) or 1
cmap=LinearSegmentedColormap.from_list('div',['#9c3c1c','#fff8ec','#006256'])
for a,key,title in zip(axs,('grants','meetings'),('Grant objectives','City meetings')):
 z=np.array(data[key+'_cal'][-1])
 a.imshow(z,vmin=-scale,vmax=scale,cmap=cmap,aspect='auto')
 a.set_title(title,loc='left',color=ink,fontsize=15,weight='bold')
 for (i,j),v in np.ndenumerate(z):
  a.text(j,i,f'{v:+.1f}',ha='center',va='center',color='white' if abs(v)>.62*scale else ink,fontsize=13)
 a.set_xticks(range(4),['Original','Order 1','Order 2','Order 3'])
 a.set_yticks(range(6),['Start '+str(i+1) for i in range(6)])
 a.spines[:].set_visible(False)
 a.tick_params(colors=ink,length=0,pad=7)
fig.text(.055,.064,'Orange  ·  dot wins',color='#9c3c1c',weight='bold',fontsize=12)
fig.text(.29,.064,'Teal  ·  radial wins',color='#006256',weight='bold',fontsize=12)
fig.text(.97,.064,'Each square pairs two models trained on identical batches.',color=ink,ha='right',fontsize=11)
fig.savefig('split.png',dpi=155)
Path('order-lab.html').write_text(Path('lab.in').read_text().replace('GRID_VALUES',json.dumps(data,separators=(',',':'))))
