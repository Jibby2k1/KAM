import matplotlib.pyplot as plt, csv, numpy as np
data=list(csv.DictReader(open('control.csv')))
finite=list(csv.DictReader(open('finite.csv')))
assert len(data)==len(finite)==12
ink='#19354d';bg='#fbfaf6'
fig,axes=plt.subplots(1,2,figsize=(12,5.6),dpi=165)
fig.patch.set_facecolor(bg)
for j,ax in enumerate(axes):
 ax.set_facecolor(bg);ax.set_axisbelow(True);ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6,labelcolor=ink);ax.grid(axis='x',alpha=.17)
 ax.set_ylim(3.63,-.62)
 ax.set_yticks(range(4),['Dot · XSum','Dot · arXiv','Radial · XSum','Radial · arXiv'] if not j else [])
 ax.set_title(['Relative sensitivity','Skip contribution to sensitivity'][j],loc='left',color=ink,fontsize=12,weight='bold')
 ax.set_xlabel(['Reader / mean perpendicular response','Percent of total   ·   signed contribution'][j])
 if not j:ax.set_xlim(0,30)
 else:ax.axvline(100,color=ink,alpha=.6,ls='--');ax.set_xlim(86,102)
 for r in data:
  a='BFT'.index(r['arm']);color=['#546985','#c16427','#087967'][a]
  y=2*(r['model']=='radial')+(r['panel']=='arXiv')+.225*(a-1)
  if not j:ax.barh(y,float(r['ratio']),height=.16,color=color)
  else:
   x=[100*float(r[k]) for k in ['skip_perp','skip']]
   ax.plot(x,[y,y],color=color,alpha=.72)
   ax.scatter(x,[y,y],edgecolor=color,facecolor=[bg,color],s=39,zorder=4)
fig.text(.05,.91,'The reader finds a sensitive direction. Which route carries it?',size=17,weight='bold',color=ink)
fig.text(.05,.846,'Filled dots show the reader direction. Open dots summarize its 191-dimensional perpendicular complement.',color=ink)
for j,(name,c) in enumerate(zip(['Baseline','Input marker','Training only'],['#546985','#c16427','#087967'])):
 fig.text(.175+j*.25,.052,'●  '+name,weight='bold',color=c)
fig.subplots_adjust(left=.15,right=.95,top=.74,bottom=.23,wspace=.18)
fig.savefig('paths.png')
