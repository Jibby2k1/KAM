import csv
import matplotlib.pyplot as plt
from pathlib import Path
layer='layercross' in Path.cwd().name
rows={r['contrast']:r for r in csv.DictReader(open('tests.csv')) if r['metric']=='cal'}
units='layer' if layer else 'pass'
widths=['192-','384-'] if layer else ['']
fig,axes=plt.subplots(1,len(widths),figsize=(11 if layer else 8,4.7),squeeze=False,sharex=True)
dark='#142f43'
fig.subplots_adjust(left=.23,bottom=.21,top=.74,right=.96)
fig.text(.035,.91,'Where does signed training help?' if layer else 'When does signed training help?',size=18,color=dark,weight='bold')
fig.text(.035,.833,'Loss saving in millinats per target   /   Adjusted intervals   /   Positive favors the first choice',size=10,color=dark)
for ax,w in zip(axes[0],widths):
 ax.axvline(0,color='#768692',lw=1)
 for y,k in enumerate(['timing','late','early']):
  for arch,c,d,m in [('dot','#1268ae',.095,'o'),('radial','#bd4b10',-.095,'D')]:
   r=rows[w+arch+'-'+k]
   x,l,h=(1000*float(r[t]) for t in ('estimate','lo','hi'))
   ax.plot([l,h],[y+d]*2,color=c,linewidth=2)
   ax.scatter(x,y+d,c=c,marker=m,s=42,label=arch.capitalize() if y==2 else None)
 ax.spines[:].set_visible(False)
 ax.set_yticks([0,1,2],['First only vs\nsecond only','Sign second '+units,'Sign first '+units] if w==widths[0] else [])
 ax.tick_params(length=0,colors=dark,pad=7)
 ax.set_ylim(-.38,2.4)
 ax.grid(axis='x',alpha=.17)
 if layer:ax.set_title('Width '+w[:-1],color=dark,size=11)
axes[0,0].legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(-.03,-.14))
fig.text(.96,.05,'PNNL reports' if layer else 'World Bank papers',ha='right',color=dark,size=10)
fig.savefig('intervals.png',dpi=180)
