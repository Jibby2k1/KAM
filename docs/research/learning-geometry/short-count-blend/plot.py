import numpy as np,csv,matplotlib.pyplot as plt
rows=list(csv.DictReader(open('scores.csv')))
fig,ax=plt.subplots(figsize=(9.7,4.9))
fig.subplots_adjust(left=.25,right=.91,bottom=.20,top=.75)
fig.text(.04,.90,'Two predictors make different mistakes',size=19,weight='bold',color='#173447')
fig.text(.04,.82,'Next-token perplexity    /    shorter bars are better    /    compare within each row',size=11,color='#405a69')
for j,i in enumerate([0,3,1,2]):
 r=rows[i];vals=np.exp([float(r[k]) for k in ['neural','count','hybrid']])
 for h,(val,col) in enumerate(zip(vals,['#4c719b','#b16028','#007363'])):
  ax.barh(j+(h-1)*.255,val/max(vals),height=.20,color=col)
  ax.text(val/max(vals)+.014,j+(h-1)*.255,f'{val:,.2f}',va='center',fontsize=9,weight='bold' if h==2 else 'normal')
ax.set_xlim(0,1.19);ax.set_ylim(3.5,-.5);ax.set_yticks(range(4),['Reuters → Reuters','BillSum → BillSum','BillSum → Reuters','Reuters → BillSum']);ax.set_xticks([])
ax.tick_params(length=0,pad=9);ax.spines[:].set_visible(False);ax.axhline(1.5,c='#b7c2c6',lw=.8)
for x,c,s in zip([.05,.25,.52],['#4c719b','#b16028','#007363'],['Small decoder','Two-token counts','Equal probability blend']):
 fig.text(x,.106,s,weight='bold',color=c,fontsize=11)
fig.text(.05,.036,'Rows show training collection → evaluation collection. All mixtures include ACL abstracts. Each row has its own scale.',size=10,color='#4d626f')
fig.savefig('blending.png',dpi=160)
