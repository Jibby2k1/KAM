import numpy as np,matplotlib.pyplot as plt,json,csv
records=json.load(open('plane.json'))
fig,axs=plt.subplots(2,3,figsize=(11.2,7.3),height_ratios=[1.45,1])
fig.subplots_adjust(left=.09,right=.975,top=.80,bottom=.155,hspace=.27,wspace=.14)
fig.text(.046,.92,'Where did the learned difference go?',weight='bold',size=20,color='#142f43')
fig.text(.046,.855,'Each path tracks the difference between spline and linear training with both branches switched off for measurement.',fontsize=11,color='#355267')
for j in range(3):
 ax,b=axs[:,j]
 for source,col,mark in [('wire','#007a70','o'),('bill','#af4a21','D')]:
  z=[r for r in records if r['seed']==71000+j and r['source']==source]
  x,y,v=np.array([[r['x'],r['y'],100*(r['outside'] or 0)] for r in z]).T
  ax.plot(x[:3],y[:3],linestyle='--',c=col,marker=mark,ms=5,lw=1.7)
  ax.plot(x[2:],y[2:],c=col,marker=mark,lw=2,ms=6)
  ax.scatter(x[2],y[2],s=130,facecolor='none',edgecolor=col,lw=1.5)
  b.plot([128,256,384,512],v[1:],marker=mark,color=col,ms=5,lw=2)
 ax.set_title('Start '+str(j+1),weight='bold');ax.axhline(0,color='#78929c',lw=.7);b.axvline(256,color='#78929c',lw=.8,ls=':')
 b.set_xticks([128,256,384,512]);b.set_xlabel('Training update')
 for a in (ax,b):
  a.spines[['right','top']].set_visible(False);a.spines[['left','bottom']].set_color('#ced6d8')
  a.tick_params(length=0,pad=5)
for row in axs:
 bottom=min(a.get_ylim()[0] for a in row);top=max(a.get_ylim()[1] for a in row)
 for a in row:a.set_ylim(bottom,top)
axs[0,0].set_ylabel('Source difference');axs[1,0].set_ylabel('Outside plane (%)')
fig.text(.05,.068,'Reuters training',color='#007a70',weight='bold');fig.text(.21,.068,'BillSum training',color='#af4a21',weight='bold')
fig.text(.374,.068,'Circles mark the switch at update 256. Solid lines follow subsequent ordinary training.',size=10)
fig.text(.05,.025,'Top panels use the two switch directions as a plane. Rightward is shared. Bottom panels show the fraction of squared length outside it.',size=10,color='#415966')
fig.savefig('operator.png',dpi=165)
