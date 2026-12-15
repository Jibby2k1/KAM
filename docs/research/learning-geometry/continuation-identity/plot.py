import matplotlib.pyplot as plt,csv,numpy as np
fig,ax=plt.subplots(1,2,figsize=(11,5))
fig.subplots_adjust(left=.075,right=.97,top=.73,bottom=.22,wspace=.28)
ink='#193448';teal='#007465';rust='#af482a'
fig.text(.04,.9,'Does distance still reveal uncertainty in ordinary text?',size=18,weight='bold',color=ink)
fig.text(.04,.81,'Correct pairwise rankings   /   50% is chance   /   higher is better',size=11,color=ink)
rows=list(csv.DictReader(open('curve.csv')))
a=ax[0]
for k,label,col in [('final','Group center',teal),('maskFinal','Masked state',rust)]:
 a.plot([int(r['epochs']) for r in rows],[float(r[k])*100 for r in rows],color=col,lw=2.3,marker='o',ms=4,label=label)
a.axhline(50,color=ink,ls=':',lw=1);a.set(ylim=(45,104),ylabel='Correct rankings (%)',xlabel='Passes through the same examples')
a.set_title('Controlled training task',loc='left',weight='bold',color=ink)
a.legend(frameon=False,loc='center right',bbox_to_anchor=(1,.25))
a=ax[1];a.axvline(50,color=ink,ls=':',lw=1)
for i,(tr,col,title) in enumerate([('wire',teal,'Reuters'),('bill',rust,'BillSum')]):
 rows=list(csv.DictReader(open(tr+'.csv')))
 q=list(csv.DictReader(open(tr+'-counts.csv')))[2]
 for j,(r,key) in enumerate([(rows[0],'end'),(rows[2],'end'),(q,'mean')]):
  m,l,h=[float(r[k])*100 for k in ([key,'low','high'] if key=='mean' else [key,'lower','upper'])]
  a.errorbar(m,2-j+.1-.2*i,xerr=[[m-l],[h-m]],fmt='o',capsize=4,color=col,label=title if j==0 else None)
a.set(yticks=[0,1,2],yticklabels=['Counts','Entropy','Radius'],ylim=(-.95,2.5),xlim=(42,68),xlabel='Correct rankings (%)')
a.legend(frameon=False,ncol=2,loc='lower left');a.set_title('Natural training mixtures',loc='left',weight='bold',color=ink)
for a in ax:a.spines[:].set_visible(False);a.tick_params(length=0)
fig.text(.04,.045,'Separate training tasks and scales. Natural reference labels use other documents. Bars show adjusted intervals within each test family.',fontsize=9,color=ink)
fig.savefig('evidence.png',dpi=160)
