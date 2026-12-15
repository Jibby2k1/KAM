from check import *
import matplotlib.pyplot as plt
def extract():
 d=load()
 # Fixed first plane, no selection by outcome
 with open('example.csv','w') as f:
  w=csv.writer(f);w.writerow(['degrees','learned','freeze','diagonal'])
  z=[]
  for tag in ['ON111','ON000','PN111']:
   c,mu=d[tag,0];v,r=parts(c)
   a=(r@(abs(v@circle)-mu))[0,0,0]
   z.append(a-a.mean())
  w.writerows(zip(theta*180/np.pi,*z))
def plot():
 rows=list(csv.DictReader(open('continuous.csv')))
 data=np.loadtxt('example.csv',delimiter=',',skiprows=1)
 f,ax=plt.subplots(1,2,figsize=(13,6.5),facecolor='#faf9f5',gridspec_kw={'width_ratios':[1.2,1]})
 f.subplots_adjust(left=.09,right=.96,wspace=.45,top=.73,bottom=.25)
 f.text(.04,.90,'What repeats when two models learn from the same start?',color='#102841',size=21,weight='bold')
 f.text(.04,.83,'Turn the input through a circle. Subtract the average response to isolate how the correction changes with direction.',size=11)
 for a in ax:
  a.set_facecolor('none')
  a.spines[['top','right']].set_visible(False)
 colors=['#146e70','#bc4f2c','#4261a0']
 for j,name in enumerate(['Learned','Fixed from start','Diagonal start']):
  ax[0].plot(data[:,0],data[:,j+1],color=colors[j],label=name,lw=2.2,ls=['-','--',':'][j])
 ax[0].axhline(0,lw=.7,color='#708090')
 ax[0].set(xlabel='Input angle (degrees)',ylabel='Change in query coordinate',xticks=[0,90,180,270,360])
 ax[0].legend(frameon=False,ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.18),columnspacing=1)
 ax[0].set_title('One coordinate of the first model',weight='bold',loc='left',pad=14)
 for i,(label,mode) in enumerate([('Freeze','native'),('Center','native'),('Axes','native'),('Axes','readout'),('Matched','readout')]):
  def group(r):
   a,b=r['recipient'],r['donor']
   return 'Axes' if a[0]!=b[0] else 'Center' if a[1]!=b[1] else 'Freeze'
  chosen=[r for r in rows if group(r)==label and r['probe']==mode and r['part']=='varying']
  for j,k in enumerate(['same','other']):
   y=4-i+.1-.2*j
   vals=[float(r[k]) for r in chosen]
   if label=='Matched':
    if j:continue
    samples=list(csv.DictReader(open('assignment.csv')))
    vals=[np.mean([float(r['matched']) for r in samples if r['recipient']==a and r['block']==b]) for a,b in dict.fromkeys((r['recipient'],r['block']) for r in samples)]
   ax[1].plot([min(vals),max(vals)],[y,y],color=['#146e70','#bc4f2c'][j],lw=3)
   ax[1].scatter(vals,[y]*len(vals),s=24,c=colors[j])
 ax[1].set(yticks=[4,3,2,1,0],yticklabels=['Freeze axes','Change centering','Change axes','Swap readout¹','Match axes first'],xlabel='Cosine similarity',xlim=(-.06,1.06),ylim=(-.5,4.5))
 ax[1].set_title('Across layers and variants',loc='left',weight='bold',pad=14)
 ax[1].text(0,-.24,'Teal  Same start',transform=ax[1].transAxes,color=colors[0],size=10)
 ax[1].text(.5,-.24,'Orange  Other starts¹',transform=ax[1].transAxes,color=colors[1],size=10)
 f.text(.045,.045,'¹ Swap the output weights between models with different axes. The matching check uses paired starts only. Points show averages.',size=10)
 f.savefig('readout-pair.png',dpi=155)
if __name__=='__main__':plot()
