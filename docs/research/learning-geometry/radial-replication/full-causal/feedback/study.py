from replay import path,read,gate,steps
import numpy as np,itertools,csv
import matplotlib.pyplot as plt
gate()
X=np.empty((2,2,2,2,6,4,len(steps),32,32))
for i in range(96):
 for a,b in itertools.product(range(2),repeat=2):
  with read(path(i,'cs'[a]+'cs'[b])) as z:
   X[i//48,i%48//24,a,b,i%6,i%24//6]=np.stack([z[f'gram{j}'][0] for j in steps])
assert np.isfinite(X).all()
assert abs(X-X.swapaxes(-1,-2)).max()<1e-11
assert abs(X.sum(-1)).max()<1e-10
assert abs((X*X).sum((-2,-1))-1).max()<1e-11
D=X[:,:,:,1]-X[:,:,:,0]
assert not D[...,0,:,:].any()
def stats(A):
 s,o=A.shape[:2]
 v=A.reshape(s*o,-1)
 ix,jx=np.indices((s*o,)*2)
 valid=(ix//o!=jx//o)&(ix%o!=jx%o)
 K=v@v.T
 den=K.trace()/len(K)
 if den==0:return 0,0,1
 M=(K*valid).reshape(s,o,s,o).sum((1,3))/valid.sum()/den
 signs=np.array(list(itertools.product((-1,1),repeat=s)))
 vals=((signs@M)*signs).sum(1)
 return np.sqrt(den),M.sum(),np.mean(vals>=M.sum()-1e-12)
rows=[]
for i,j,k in itertools.product(range(2),repeat=3):
 for h,step in enumerate(steps):
  A=D[i,j,k,:,:,h]
  rms,agree,tail=stats(A)
  loo=[stats(np.delete(A,r,axis=ax))[1] for ax in (0,1) for r in range(A.shape[ax])]
  rows.append([192*(i+1),['dot','radial'][j],'CS'[k],step,rms,agree,tail,min(loo),max(loo)])
  if step==2048:print(*rows[-1][:3],*[round(x,6) for x in rows[-1][4:]])
with open('geometry/trajectory.csv','w') as f:
 w=csv.writer(f);w.writerow(['width','scorer','first','step','rms','agreement','sign_tail','min_delete','max_delete']);w.writerows(rows)
fig,axs=plt.subplots(1,3,figsize=(13,4.8),gridspec_kw={'width_ratios':[1.15,1,1]})
fig.subplots_adjust(left=.07,right=.94,wspace=.32,bottom=.21,top=.73)
fig.text(.035,.908,'Can layer two change what layer one learns?',size=19,weight='bold',color='#133349')
fig.text(.035,.825,'Same first-layer rule, different second-layer training. Each map averages 48 paired differences over starts, orders and first-layer rules.',size=10)
maps=D[:,:,:,:,:,-1].mean((2,3,4))
limit=abs(maps).max()
for j,lab in enumerate(['Dot','Radial']):
 for i in range(2):
  a=D[i,j]
  rms=np.sqrt(np.square(a).sum((-2,-1)).mean((0,1,2)))
  axs[0].plot(range(len(steps)),rms,marker='o' if i else 's',ls='-' if i else '--',color=['#1767a0','#bf501a'][j],label=f'{lab} {192*(1+i)}')
 ax=axs[j+1]
 im=ax.imshow(maps[1,j],cmap='RdBu_r',vmin=-limit,vmax=limit)
 ax.set_title(lab+' · width 384 · final update',size=11)
 ax.set_xticks([0,8,16,24,31]);ax.set_yticks([0,8,16,24,31])
 ax.set_xlabel('Probe state')
axs[0].set_xticks(range(len(steps)),steps,rotation=30);axs[0].legend(frameon=False,fontsize=8)
axs[0].set_title('RMS change in layer-one geometry',size=11);axs[0].spines[['right','top']].set_visible(False)
axs[0].set_xlabel('Training update')
fig.colorbar(im,cax=fig.add_axes([.95,.28,.01,.38]))
fig.text(.36,.046,'Blue shows lower centered inner products, red higher. Axes index the same 32 fixed probe states.',size=9)
fig.savefig('geometry/feedback.png',dpi=165)
# Normalize individual centered states, removing the diagonal magnitude signal.
diagonal=X.diagonal(axis1=-1,axis2=-2)
assert diagonal.min()>0
C=X/np.sqrt(diagonal[...,None,:]*diagonal[...,None])
A=C[:,:,:,1,:,:,-1]-C[:,:,:,0,:,:,-1]
with open('geometry/cosine.csv','w') as f:
 w=csv.writer(f);w.writerow(['width','arch','first','offdiag_rms','agreement','min_drop_window','max_drop_window'])
 for i,j,k in itertools.product(range(2),repeat=3):
  a=A[i,j,k]
  rms,b,_=stats(a)
  drop=[stats(a[:,:,ix,:][:,:,:,ix])[1] for ix in ((np.arange(32)//4)!=m for m in range(8))]
  w.writerow([192*(i+1),['dot','radial'][j],'CS'[k],rms/np.sqrt(32*31),b,min(drop),max(drop)])
for i in range(2):
 dots,rads=A[i].mean((1,2,3))
 print('cosine-map agreement',192*(i+1),np.vdot(dots,rads)/np.linalg.norm(dots)/np.linalg.norm(rads))
