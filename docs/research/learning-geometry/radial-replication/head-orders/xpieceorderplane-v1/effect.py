import matplotlib.pyplot as p,csv,numpy as np
ink='#132943'
p.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#97a7b7'})
f,axes=p.subplots(2,2,figsize=(12,8))
f.subplots_adjust(left=.08,right=.965,bottom=.155,top=.795,hspace=.5,wspace=.19)
f.text(.045,.935,'Which heads will matter at the end of training?',size=20,weight='bold')
f.text(.045,.878,'Layer two   /   One fixed set of trained models tested on national laboratory reports and European project summaries',size=11)
steps=[0,32,128,512,1024,1536,2048]
for j,name in enumerate(['dot','radial']):
 a,b=axes[:,j]
 a.set_title(name.title()+'   /   Final cost gap for the chosen head',loc='left',weight='bold')
 b.set_title(name.title()+'   /   Alignment after removing the shared pattern',loc='left',weight='bold',size=11)
 for i,(panel,c,path) in enumerate([('PNNL','#1765aa','../xpieceheadtime-v1/tests.csv'),('CORDIS','#b44122','../xpieceheadtransfer-v1/timing_tests.csv')]):
  data={r['contrast']:r for r in csv.DictReader(open(path)) if r['metric']=='cal'}
  v=np.array([[float(data[name+'-2-final-'+str(t)][k]) for k in ['estimate','lo','hi']] for t in steps])*1000
  a.errorbar(np.arange(7)+(i-.5)*.21,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],color=c,fmt='o',capsize=3,label=panel)
  r=[k for k in csv.DictReader(open('link.csv')) if k['source']==panel and k['layer']=='2' and k['metric']=='loss' and k['seed']=='all' and k['scorer']==name]
  assert [int(k['step']) for k in r]==steps
  b.plot(np.arange(1,7),[float(k['conditional']) for k in r[1:]],marker=['o','s'][i],color=c,lw=1.9,label=panel)
 for ax in [a,b]:
  ax.set_xticks(range(7),steps)
  ax.axhline(0,c='#8696aa',ls='--',lw=1)
  ax.grid(axis='y',alpha=.17)
  ax.set_xlim(-.45,6.45)
 b.set_xlabel('Update used to measure attention')
 a.set_ylim(-90,150);b.set_ylim(-.25,1.05)
 if not j:
  a.set_ylabel('Millinats per target');b.set_ylabel('Within-start cosine')
  a.legend(frameon=False,loc='upper left',ncol=2)
f.text(.05,.051,'Top   Selected minus average of the other two heads under suppression. Bars show adjusted bootstrap intervals.',size=10)
f.text(.05,.025,'Bottom   Descriptive alignment of order differences with final suppression costs. Undefined at initialization. Updates shown at equal spacing.',size=10)
f.savefig('dependence.png',dpi=165)
