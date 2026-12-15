import csv,matplotlib.pyplot as plt
r=list(csv.DictReader(open('scores.csv')))
fig,(a,b)=plt.subplots(1,2,figsize=(11.8,5.2))
fig.subplots_adjust(left=.16,right=.965,top=.72,bottom=.23,wspace=.55)
colors=['#196b69','#b74820']
for i in range(3):
 row=r[i*4:i*4+2]
 vals=[float(x['evaluation']) for x in row]
 a.plot(vals,[2-i]*2,c='#9aabb7',lw=2)
 for j,val in enumerate(vals):
  a.scatter(val,2-i,s=[94,44][j],marker=['o','D'][j],c=colors[j],zorder=4)
  a.text(val,2-i+(.17 if j else -.22),f'{val:.1f}',ha='center',va='center',color=colors[j],fontsize=10)
a.set(xlim=(236,343),ylim=(-.45,2.45),yticks=[2,1,0],yticklabels=['16 windows\n240 prefixes','240 windows\n240 prefixes','240 windows\n3,600 prefixes'])
a.set_title('Error on separate windows',loc='left',weight='bold',pad=10)
for i,row in enumerate(list(csv.DictReader(open('variation.csv')))[:2]):
 v=float(row['averaged']);d=float(row['dispersion'])
 b.barh(1-i,v,color='#dce6ed',height=.46)
 b.barh(1-i,d,left=v,color=colors[i],height=.46)
 b.text(v-4,1-i,f'{v:.1f}',va='center',ha='right',color='#182f48')
 b.text(v+d+3,1-i,f'+{d:.1f}',va='center',ha='left',color=colors[i],weight='bold')
b.set(xlim=(0,410),ylim=(-.55,1.55),yticks=[0,1],yticklabels=['Attention','Ordinary'],xticks=[0,100,200,300])
b.set_title('Why the 16-window fits differ',loc='left',weight='bold',pad=10)
for ax in [a,b]:
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=8)
 ax.grid(axis='x',color='#e3eaf0');ax.set_axisbelow(True)
fig.text(.035,.92,'The attention fit paid a higher price for variation across samples',color='#182f48',size=18,weight='bold')
fig.text(.035,.825,'●  Ordinary least squares',color=colors[0],size=12)
fig.text(.29,.825,'◆  Attention weighting',color=colors[1],size=12)
fig.text(.56,.825,'Gray = average map    ·    Color = dispersion cost',size=11)
fig.text(.035,.055,'Attention KL in trillionths of a nat, lower is better. Left axis is zoomed. First head after one readout update, 16 starts.',size=10.5)
fig.savefig('spread.png',dpi=165)
