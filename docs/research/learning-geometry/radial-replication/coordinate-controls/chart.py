import csv,matplotlib.pyplot as plt
r=list(csv.DictReader(open('sensitivity.csv')))
fig,ax=plt.subplots(figsize=(11.5,5.4),dpi=160)
bg='#fbfaf6';ink='#19354d';fig.patch.set_facecolor(bg);ax.set_facecolor(bg)
ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6,labelcolor=ink)
ax.set_xticks([1,2,4,8,12,16,20,24]);ax.set_xlim(0,24);ax.grid(axis='x',alpha=.15)
ax.set_yticks(range(4),['Dot · XSum','Dot · arXiv','Radial · XSum','Radial · arXiv'])
ax.invert_yaxis();ax.axvspan(.8,1.25,color='#ccd4d9',alpha=.75)
for row in r:
 i='BFT'.index(row['arm']);c=['#506283','#c36226','#00776c'][i]
 y=2*int(row['model']=='radial')+int(row['source']=='arXiv')+(i-1)*.215
 x=[float(row['median_to_selected']),float(row['median_to_mean'])]
 ax.plot(x,[y,y],lw=1.6,color=c);ax.scatter(x[1],y,facecolor=bg,edgecolor=c,s=42);ax.scatter(x[0],y,c=c,s=40)
ax.set_xlabel('Median sensitivity ratio   /   probe direction divided by control')
fig.text(.05,.91,'Even the closest sampled control falls short',color=ink,fontsize=18,weight='bold')
fig.text(.05,.84,'Filled dots use the closest pair. Open dots use the mean of 16 pairs. The gray band marks a match.',color=ink,fontsize=11)
for i,(c,name) in enumerate(zip(['#506283','#c36226','#00776c'],['Baseline','Input marker','Training only'])):
 fig.text(.14+.26*i,.053,'●  '+name,color=c,weight='bold',fontsize=11)
fig.subplots_adjust(top=.755,bottom=.237,left=.172,right=.951)
fig.savefig('sensitivity.png')
