import csv
from matplotlib import pyplot as plt
with open('strata.csv') as f:r=list(csv.DictReader(f))
with open('sensitivity.csv') as f:s=list(csv.DictReader(f))
fg='#19314a';bg='#faf9f5'
fig,(a,b)=plt.subplots(1,2,figsize=(11.7,5.3))
fig.patch.set_facecolor(bg)
fig.subplots_adjust(left=.10,right=.95,bottom=.25,top=.71,wspace=.38)
fig.text(.036,.89,'Do repeated phrases explain the benefit of the correction?',size=19,weight='bold',color=fg)
fig.text(.036,.81,'Both samples originally excluded 32-token training matches. Shorter spans still repeat.',size=12,color=fg)
for ax in (a,b):
 ax.set_facecolor(bg)
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6,colors=fg)
a.set_title('Passages with a training match',loc='left',color=fg,weight='bold')
b.set_title('Loss added by removing the correction',loc='left',color=fg,weight='bold')
a.set_xticks([10,15,20,25,32]);a.set_xlabel('Length of exact match in tokens',color=fg);a.set_ylabel('Passages out of 512',color=fg)
a.axvline(20,color='#b0a897',ls=':')
b.axvline(0,color='#998f84',lw=1)
b.set_yticks([1,0],['No match','Match'])
b.set_ylim(-.58,1.58);b.set_xlim(-.2,8.2)
b.set_xlabel('Millinats per token at the 20-token cutoff',color=fg)
for p,col,marker,offset in [('wire','#107b86','o',.14),('bill','#b95120','s',-.14)]:
 d=[k for k in s if k['panel']==p]
 a.plot([int(k['length']) for k in d],[int(k['matches']) for k in d],color=col,marker=marker,lw=2)
 count=int(d[2]['matches'])
 a.text(21,count+23,str(count),color=col,weight='bold')
 for k in r:
  if k['panel']==p and k['group']!='difference' and k['contrast']=='removal':
   y=int(k['group']=='unmatched')+offset
   b.plot([float(k['low']),float(k['high'])],[y,y],lw=1.8,color=col)
   b.plot(float(k['mean']),y,color=col,marker=marker,ms=7)
fig.text(.038,.075,'●  Reuters',weight='bold',color='#107b86')
fig.text(.17,.075,'■  BillSum',weight='bold',color='#b95120')
fig.text(.31,.075,'Bars adjust for 18 tests. An exact match can include formatting or common expressions.',color=fg,size=10)
fig.savefig('span-check.png',dpi=165)
