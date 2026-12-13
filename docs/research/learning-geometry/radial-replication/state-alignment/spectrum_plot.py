from pathlib import Path
import csv,sys
import numpy as np
def geometry(q):
 d=len(q)
 np.testing.assert_allclose(q.T@q,np.eye(d),rtol=0,atol=1e-10)
 s=np.linalg.svd(q-np.eye(d),compute_uv=False)
 v=s**2
 np.testing.assert_allclose(v.sum(),2*(d-np.trace(q)),rtol=1e-9,atol=1e-10)
 assert s.max()<=2+1e-10 and v.sum()>0
 angles=np.degrees(2*np.arcsin(np.minimum(1,s/2)))
 return angles,dict(rms=np.sqrt(v.mean()),effective=v.sum()**2/(v@v)/d,
                    half=(1+np.searchsorted(np.cumsum(v),v.sum()/2))/d,
                    median_deg=np.median(angles),largest_deg=angles[0])
def test():
 q=np.array([[0.,1,0,0],[-1,0,0,0],[0,0,-1,0],[0,0,0,1]])
 a,m=geometry(q)
 np.testing.assert_allclose(a,[180,90,90,0])
 np.testing.assert_allclose(m['effective'],2/3)
 u,_=np.linalg.qr(np.random.default_rng(302).normal(size=(4,4)))
 np.testing.assert_allclose(geometry(u@q@u.T)[0],a,atol=5e-6)
 print('Verified right angle, reflection, fixed direction and orthogonal conjugation.')
def run():
 import matplotlib.pyplot as plt
 from replay import verified
 verified()
 fig,axes=plt.subplots(1,2,figsize=(11,5.3))
 fig.subplots_adjust(left=.08,right=.96,top=.74,bottom=.24,wspace=.26)
 fig.text(.04,.904,'How far did the alignment move the coordinate system?',fontsize=17,weight='bold',color='#163248')
 fig.text(.04,.826,'Equivalent angles of the fitted orthogonal maps   /   24 paired fits per line   /   Separate vertical scales',fontsize=10)
 detail=[];curves=[]
 for j,ax in enumerate(axes):
  ax.set_title(['Same prefixes','Shuffled windows'][j],loc='left',weight='bold')
  for g in range(4):
   width=[192,384][g//2];arch=['dot','radial'][g%2]
   aa=[]
   for i in range(24*g,24*(g+1)):
    with np.load(Path('receipts')/f'align-{i}.npz') as d:
     a,m=geometry(d['rotation'][j])
    aa.append(a)
    detail.append(dict(width=width,arch=arch,start=i%6,order=i%24//6,sham=j,**m))
   y=np.mean(aa,axis=0)
   x=np.arange(1,width+1)*100/width
   curves.extend([dict(width=width,arch=arch,sham=j,rank=k+1,angle_deg=v) for k,v in enumerate(y)])
   ax.plot(x,y,color=['#027775','#c25122'][g%2],ls=['-','--'][g//2],lw=2,label=f'{width} {arch}')
  ax.set_xlabel('Directions ordered by displacement (%)')
  ax.set_ylabel('Angle (degrees)')
  ax.set_ylim(bottom=0);ax.grid(alpha=.16);ax.spines[['right','top']].set_visible(False)
 axes[0].legend(ncol=2,bbox_to_anchor=(1.08,-.24),loc='upper center',frameon=False)
 fig.savefig('angles.png',dpi=180)
 for name,data in [('spectrum_cells',detail),('angle_curves',curves)]:
  with open(name+'.csv','w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
if __name__=='__main__':
 test()
 if len(sys.argv)==1:run()
