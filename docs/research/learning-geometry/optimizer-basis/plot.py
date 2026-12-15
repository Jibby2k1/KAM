import matplotlib.pyplot as plt
import numpy as np,csv
r=list(csv.DictReader(open('angles.csv')))
s=list(csv.DictReader(open('summary.csv')))
fig,(a,b)=plt.subplots(1,2,figsize=(11.3,4.65))
for kind,axis,name,color in [('raw','input','Rotate feature axes','#026d75'),('raw','output','Rotate output axes','#b64925'),('centered','input','Center, then rotate features','#66619a')]:
 data=[v for v in r if v['arm']=='O' and v['feature']==kind and v['axis']==axis]
 a.plot([float(v['angle']) for v in data],[100*float(v['share']) for v in data],label=name,lw=2.2,color=color)
a.set_ylim(40,100);a.set_xlim(0,90);a.set_xticks([0,22.5,45,67.5,90],['0°','22.5°','45°','67.5°','90°'])
a.set_yticks([50,70,90],['50%','70%','90%'])
a.set_title('First update devoted to the sum',fontsize=12)
a.set_xlabel('Rotation before the optimizer step')
a.legend(loc='lower center',bbox_to_anchor=(.5,-.51),frameon=False,fontsize=9)
x=[float(v['nats'])*1e6 for v in s if v['arm']=='O']
for j,v in enumerate(x):
 b.barh(4-j,v,color=['#026d75','#b64925','#334259','#657996','#91a6bf'][j],height=.56)
 b.text(v+max(x)*.02,4-j,f'{v:.2f}',va='center',fontsize=9)
b.set_yticks(range(4,-1,-1),['AdamW','45° features','Gradient','Mean term','Remainder'])
b.set_xlim(min(0,min(x)*1.3),max(x)*1.24)
b.set_title('Next-batch loss saved at equal step length',fontsize=12)
b.set_xlabel('Millionths of a nat per target')
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True);ax.tick_params(length=0)
fig.suptitle('Same predictions at the start, different learning directions',fontsize=15,fontweight='bold')
fig.subplots_adjust(left=.07,right=.98,top=.8,bottom=.32,wspace=.39)
fig.text(.78,.08,'Random perpendicular query  ·  16 starts\nReadout only  ·  first training update',ha='center',fontsize=10)
fig.savefig('basis.png',dpi=130)
