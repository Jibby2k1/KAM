import csv,numpy as np,matplotlib.pyplot as p
r=list(csv.DictReader(open('scores.csv')))
t=list(csv.DictReader(open('tests.csv')))
ink='#142c40'; blue='#225e99'; amber='#bd4921'
p.rcParams.update({'text.color':ink,'axes.titlecolor':ink,'axes.edgecolor':'#a6b8c1','xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False})
f,axes=p.subplots(1,2,figsize=(11,5.4))
f.subplots_adjust(left=.1,right=.97,bottom=.24,top=.73,wspace=.25)
f.text(.055,.91,'A correct ideal target can still be harder to learn',weight='bold',size=19)
f.text(.055,.835,'Excess log loss over ordinary training, in millinats per target. Lower is better.',size=12)
for j,ax in enumerate(axes):
 ax.set_title(['Neural model alone','Equal blend with counts'][j],loc='left',weight='bold',size=13)
 ax.axhline(0,c=ink,lw=1)
 ax.grid(axis='y',alpha=.22)
 ax.set_axisbelow(True)
 for i,(a,c) in enumerate([('dot',blue),('radial',amber)]):
  for k,arm in enumerate(['hybrid','proper']):
   name=a+'-'+['neural','mix'][j]+'-ordinary-'+arm
   row=next(v for v in t if v['contrast']==name and v['metric']=='cal')
   v,lo,hi=[-1000*float(row[z]) for z in ('estimate','hi','lo')]
   x=k+.23*(i-.5)
   ax.bar(x,v,.21,color=c,label=a.title() if k==0 else None)
   ax.errorbar(x,v,yerr=[[v-lo],[hi-v]],fmt='none',ecolor=ink,capsize=4)
   ax.annotate(f'{v:.1f}',(x,hi),xytext=(0,6),textcoords='offset points',ha='center',weight='bold')
 ax.set_xlim(-.48,1.48);ax.set_ylim(0,[165,46][j])
 ax.set_xticks([0,1],['Half ordinary','Smoothed'])
 ax.legend(frameon=False,loc='upper left')
f.text(.055,.082,'1,024 RFC abstracts   /   24 fits per scorer   /   Paired intervals adjusted for 36 comparisons. The panels use different scales.',size=10)
f.savefig('proper.png',dpi=160)
