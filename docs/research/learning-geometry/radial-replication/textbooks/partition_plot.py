from plot import *
fig,axs=plt.subplots(1,2,figsize=(12.8,6.6),sharey=True)
fig.subplots_adjust(left=.19,right=.975,top=.755,bottom=.18,wspace=.08)
ink='#102c40';colors=['#09817a','#b05021']
names=['Equal mean','Government','Sociology','Psychology','U.S. History','Philosophy','Economics','Writing']
def select(book,arch,arm):
 rows=read('trajectory.csv' if book<0 else 'by_book.csv')
 row,=[r for r in rows if r['model']==arch+'-'+arm and r['step']=='2048' and int(r.get('book',-1))==book]
 return np.array(list(map(float,[row['rare_cal'],row['common_cal'],row['cal']])))
x=np.array([[1000*(select(b,a,'C')-select(b,a,'U')) for b in range(-1,7)] for a in ['dot','radial']])
np.testing.assert_allclose(x[:,:,:2].sum(2),x[:,:,2],atol=1e-10)
fig.text(.05,.912,'Do rare targets change the comparison in textbooks?',weight='bold',size=19,color=ink)
fig.text(.05,.832,'Rare targets',color=colors[0],weight='bold',size=12)
fig.text(.21,.832,'Common targets',color=colors[1],weight='bold',size=12)
fig.text(.41,.832,'◆  Total saving from using uniform smoothing in place of count guidance',color=ink,size=11)
for ax,values,title in zip(axs,x,['Dot attention','Radial attention']):
 ax.axhspan(6.5,7.5,color='#edf3f6');ax.axvline(0,color=ink,linewidth=1)
 for i,(u,v,total) in enumerate(values):
  for j,t in enumerate([u,v]):ax.barh(7-i+.12-.24*j,t,height=.21,color=colors[j])
  ax.plot(total,7-i,'D',color=ink,mec='white',ms=8)
 ax.set_ylim(-.5,7.5);ax.set_yticks(range(7,-1,-1),names)
 ax.grid(axis='x',alpha=.22);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7,colors=ink)
 ax.set_xlim(min(0,x.min())-3,max(0,x.max())+3)
 ax.set_title(title,loc='left',fontsize=12,weight='bold',color=ink)
 for s in ax.spines.values():s.set_visible(False)
fig.text(.05,.09,'Millinats per token. Positive values favor uniform smoothing. Each contribution is divided by all targets in the book.',color=ink)
fig.text(.05,.043,'Rare targets appeared fewer than ten times in one pass over training data. This breakdown is descriptive.',color=ink)
fig.savefig('frequency.png',dpi=155)
