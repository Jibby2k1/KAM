import numpy as np,csv,itertools
import matplotlib.pyplot as plt
out=[]
for m,a,p in itertools.product(['dot','radial'],'BFT',[0,1]):
 z=np.load(f'{m}-48107-{a}.npz')
 row=dict(model=m,arm=a,source=['XSum','arXiv'][p])
 for pre,k in [('orig','original'),('','radius')]:
  d=dict(zip(z[pre+'fields'],z[pre+'d128_'+str(p)][:,0].T))
  mean=lambda key:.5*(d['plus'+key]+d['minus'+key])
  matched=abs(np.log(d['best']/d['f']))<=np.log(1.25)
  delta=d['remove']-mean('')
  if not pre:
   assert d['eligible'].min()==1
   assert np.max(abs(d['remove_radius']-mean('_radius')))<1e-7
   for name in ('length_err','radius_err','odds_err'):
    assert max(np.max(abs(d[i+'_'+name])) for i in ('plus','minus'))<1e-4
  row.update(removal=d['remove'].mean()*1000,erase_radius=d['remove_radius'].mean())
  row.update({k+'_coverage':matched.mean(),k+'_contrast':1000*delta.mean(),k+'_matched':1000*delta[matched].mean() if matched.any() else np.nan,k+'_dr':mean('_radius').mean()})
  if pre:old=matched;old_delta=delta
  else:
   common=matched&old
   row.update(common=common.sum(),shift=1000*(delta-old_delta)[common].mean() if common.any() else np.nan)
 out.append(row)
with open('scores.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
fig,axes=plt.subplots(1,2,figsize=(12,6),dpi=155)
ink='#19354d';bg='#fbfaf6';fig.patch.set_facecolor(bg)
for i,ax in enumerate(axes):
 ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.tick_params(length=0,labelcolor=ink,pad=5)
 ax.axvline(0,color=ink,lw=1,alpha=.3);ax.grid(axis='x',alpha=.15)
 ax.set_yticks(range(12),[r['model'].title()+' · '+r['arm']+' · '+r['source'] if not i else '' for r in out]);ax.invert_yaxis()
 for j,r in enumerate(out):
  key='_dr' if i==0 else '_contrast'
  x,y=r['original'+key],r['radius'+key]
  ax.plot([x,y],[j,j],lw=1,c=ink,alpha=.5)
  ax.scatter(x,j,c='#c36b26',s=35,zorder=3);ax.scatter(y,j,c='#00776c',s=35,zorder=3)
  if not i:ax.scatter(r['erase_radius'],j,marker='x',color=ink,s=70,zorder=4)
 ax.set_title(['Mean change in whitened radius','Removal cost beyond control'][i],fontsize=12,loc='left',color=ink,weight='bold')
 ax.set_xlabel(['Whitened units','Millinats per next token'][i],color=ink)
fig.text(.05,.93,'How much does the choice of control matter?',fontsize=17,weight='bold',color=ink)
fig.text(.05,.866,'One CPU start after 128 updates  /  64 edits per row  /  all recipients before sensitivity filtering',color=ink)
for x,c,label in [(.15,'#c36b26','●  Original control'),(.41,'#00776c','●  Radius matched'),(.68,ink,'×  Coordinate removed')]:fig.text(x,.05,label,color=c,weight='bold')
fig.subplots_adjust(left=.16,right=.96,top=.77,bottom=.205,wspace=.26)
fig.savefig('controls.png')
for k in out[0]:
 if isinstance(out[0][k],str):continue
 x=np.array([r[k] for r in out])
 print(k,np.round([x.min(),x.mean(),x.max()],6))
