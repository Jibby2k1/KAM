import numpy as np,matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
z=np.load('aggregate.npz')['held']
ink='#112f43';blue='#17668b';red='#ba5022'
fig,axes=plt.subplots(1,3,figsize=(14,6.2),gridspec_kw={'width_ratios':[.9,1,1]})
fig.subplots_adjust(left=.04,right=.98,top=.72,bottom=.25,wspace=.3)
fig.text(.035,.89,'Can the decoder combine letters?',color=ink,weight='bold',fontsize=23)
fig.text(.035,.809,'Each letter alone leaves two possible records. The model must answer correctly under all 16 value assignments.',color=ink,fontsize=13)
a=axes[0];a.set_xlim(-.8,4.8);a.set_ylim(-1.05,4.4);a.axis('off')
a.set_title('One paired list',weight='bold',color=ink,fontsize=14)
for j,s in enumerate(['abmno','abmpq','abrnq','abrpo']):
 for k,l in enumerate(s):
  match=s[k]=='abmno'[k]
  fc=('#e6ecf1' if k<2 else '#c6efe4' if match else '#f7e6d8')
  a.add_patch(FancyBboxPatch((k-.41,3-j-.39),.83,.79,boxstyle='round,pad=.025,rounding_size=.08',fc=fc,ec='none'))
  a.text(k,3-j,l,ha='center',va='center',color=ink,fontsize=16,weight='bold' if k>1 else 'normal')
a.text(2,3.86,'Query   a b m n o',color=ink,ha='center',weight='bold',fontsize=13)
a.text(2,-.94,'Green letters match the suffix.',ha='center',fontsize=10,color=ink)
for i,a in enumerate(axes[1:]):
 a.set_title(['Dot attention','Radial attention'][i],weight='bold',color=ink,fontsize=14)
 for j in range(2):
  for k in range(2):
   y=z[i,:,j,k,1,:,:,2].mean((0,2))*100
   a.plot([0,64,128,256,512,1024],y,ls=['--','-'][k],marker=['o','s'][j],lw=2,ms=4,color=[blue,red][j],label=['Raw','Pooled'][j]+'  ·  '+['distinct','paired'][k]+' training')
 a.set_ylim(-4,104);a.axhline(50,color=ink,alpha=.65,lw=1,ls=':')
 a.set_xticks([0,256,512,768,1024]);a.grid(axis='y',alpha=.17);a.spines[['left','top','right']].set_visible(False)
 a.set_xlabel('Training updates')
axes[1].set_ylabel('Paired queries passed (%)')
fig.legend(*axes[1].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.087),ncol=4,frameon=False)
fig.text(.037,.04,'1,024 held questions  /  Nine paired starts  /  Dotted line marks the 50% ceiling for a reader restricted to one fixed letter.',color=ink,fontsize=11)
fig.savefig('combine.png',dpi=155);fig.savefig('thumb.png',dpi=75)
