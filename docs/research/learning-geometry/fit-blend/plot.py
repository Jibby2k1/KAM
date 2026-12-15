import csv,numpy as np,matplotlib.pyplot as plt
r=list(csv.DictReader(open('points.csv')))
fig,axes=plt.subplots(1,2,figsize=(11.6,5),sharey=True)
fig.subplots_adjust(left=.17,right=.96,top=.69,bottom=.23,wspace=.15)
for a,key,title in zip(axes,['weight','selected'],['Weight on attention fit (%)','Saving over ordinary regression']):
 a.axvline(0,color='#93a9b6',lw=1)
 for i,k in enumerate(['clustered','spread','pooled']):
  vals=np.array([float(z[key]) for z in r if z['layout']==k])*(100 if key=='weight' else 1)
  color=['#116d66','#116d66','#b44d25'][i]
  a.scatter(vals,2-i+np.linspace(-.25,.25,16),c=color,alpha=.49,s=29,edgecolors='none')
  a.scatter(vals.mean(),2-i,c=color,marker='D',s=72,edgecolor='white',zorder=5)
 a.set(yticks=[2,1,0],yticklabels=['16 windows\n240 prefixes','240 windows\n240 prefixes','240 windows\n3,600 prefixes'],ylim=(-.48,2.48))
 a.set_title(title,loc='left',fontsize=13,weight='bold')
 a.spines[:].set_visible(False)
 a.tick_params(length=0,pad=6)
 a.set_axisbelow(True)
 a.grid(axis='x',color='#e4ebee')
fig.text(.04,.90,'A small move toward attention weighting helped on separate windows',size=17,color='#162f49',weight='bold')
fig.text(.04,.80,'Calibration chose the weight on the left. The right shows the result on a different 128 windows.',size=12)
fig.text(.04,.05,'Each dot is one start. Diamonds are means. Savings in attention KL are trillionths of a nat per distribution.',size=11)
fig.savefig('blend.png',dpi=170)
