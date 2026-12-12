import json,matplotlib.pyplot as plt,numpy as np
sets=[json.load(open('seam.json')),json.load(open('summary.json'))]
fig,axes=plt.subplots(1,3,figsize=(11.2,4.45))
fig.subplots_adjust(left=.075,right=.98,top=.74,bottom=.24,wspace=.27)
ink='#1e3852';teal='#007268';rust='#b74b1d'
fig.suptitle('Which encoding wins depends on where the prefix ends',x=.025,ha='left',fontsize=17,color=ink,weight='bold')
for a,n,title in zip(axes,sets[0],['C4','arXiv','PubMed']):
 for j,(k,col) in enumerate([('S',ink),('M',rust),('arithmetic',teal)]):
  for model,style,marker in [('dot','--','o'),('radial','-','x')]:
   y=[s[n][model][k]['loss'] for s in sets]
   a.plot([0,1],y,ls=style,marker=marker,color=col,lw=1.8,ms=6)
 a.set_title(title,weight='bold')
 a.set(xticks=[0,1],xticklabels=['65 tokens','64–128 bytes'],xlim=(-.14,1.14),ylim=(2.1,3.55))
 a.grid(axis='y',alpha=.25);a.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Next-byte loss in nats')
for x,c,k in [(.075,ink,'Separate spaces'),(.26,rust,'Reattached spaces'),(.46,teal,'Probability average')]:
 fig.text(x,.108,'●  '+k,color=c,weight='bold',fontsize=10)
fig.text(.71,.108,'○  Dot       ×  Radial',fontsize=10)
fig.text(.075,.037,'Compare methods vertically at each cut. The two cuts predict different bytes. Lower is better.',color=ink,fontsize=10)
fig.savefig('cuts.png',dpi=175)
