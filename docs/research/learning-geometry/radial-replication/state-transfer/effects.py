import csv
import matplotlib.pyplot as plt
rows={(r['contrast'],r['metric']):r for r in csv.DictReader(open('tests.csv'))}
fig,axes=plt.subplots(2,2,figsize=(11,6.4))
fig.subplots_adjust(left=.17,right=.97,top=.79,bottom=.17,wspace=.22,hspace=.48)
fig.text(.035,.93,'Can the first layer carry the training gain?',size=20,weight='bold',color='#152c44')
fig.text(.035,.866,'PNNL   /   1,024 reports   •   6 starts × 4 orders   •   Both models clamp weights at evaluation',size=11)
for k,(ax,(c,title)) in enumerate(zip(axes.flat,[('total','Whole model gain'),('insertion','Insert signed model states'),('removal','Cost of removing those states'),('specificity','Insertion gain over rotated shams')])):
 ax.axvline(0,color='#788899',lw=1,ls='--')
 ax.set_title(title,loc='left',fontsize=12,fontweight='bold')
 for y,name in enumerate(['192-dot','192-radial','384-dot','384-radial']):
  r=rows[(name+'-'+c,'cal')]
  x,l,h=[1000*float(r[v]) for v in ('estimate','lo','hi')]
  ax.errorbar(x,y,xerr=[[x-l],[h-x]],fmt='o',capsize=4,lw=2,color=['#116d79','#ba512c'][y%2])
 ax.margins(x=.12,y=.2)
 ax.set_yticks(range(4),['192   Dot','192   Radial','384   Dot','384   Radial'] if k%2==0 else ['']*4)
 ax.invert_yaxis()
 ax.spines[['top','left','right']].set_visible(False)
 ax.tick_params(axis='y',length=0)
 ax.grid(axis='x',alpha=.13)
fig.text(.035,.055,'Millinats per target   •   Separate horizontal scales   •   Paired 95% intervals adjusted across 48 comparisons',fontsize=10)
fig.savefig('transfer.png',dpi=180)
