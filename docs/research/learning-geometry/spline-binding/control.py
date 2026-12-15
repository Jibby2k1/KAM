from pathlib import Path
s=Path('pair.py').read_text()
s=s[:s.index("with open('pairs.csv'")].replace(" w.requires_grad_()",''' h=w[:,5:].reshape(10,2,3)
 lengths=h[:,:,:2].norm(dim=-1,keepdim=True)
 orig=h[:,:,:2].clone()/lengths
 alpha=t.atan2(orig[:,0,1],orig[:,0,0])
 if mode=='axes':alpha.fill_(0)
 if mode=='offset':alpha.fill_(np.pi/8)
 if mode in ['axes','offset','ortho']:
  r=t.stack([alpha,alpha-np.pi/2],1)
  h[:,:,:2]=np.sqrt(2)*t.stack([r.cos(),r.sin()],-1)
 elif mode=='scale':h[:,:,:2]=np.sqrt(2)*orig
 elif mode=='small':h[:,:,:2]=lengths*base[:,:2]/np.sqrt(2)
 if mode!='random':h[:,:,2]=0
 init=h.clone()
 w.requires_grad_()''').replace('  return w.numpy()', '''  for j,bend in enumerate([init,w[:,5:].reshape(10,2,3)]):
   x=t.nn.functional.normalize(bend[:,:,:2],dim=2)
   ang=t.rad2deg((x[:,0]*x[:,1]).sum(1).abs().clamp(0,1).acos())
   for i in range(10):angles.writerow([mode,i,j,float(ang[i])])
  return w.numpy()''')
exec(s)
with open('controls.csv','w') as f,open('angles.csv','w') as g:
 out=csv.writer(f);out.writerow('broad mode seed outer grid separated'.split())
 angles=csv.writer(g);angles.writerow('mode seed final degrees'.split())
 v={k:train(k,False) for k in ['complement','scale','axes','ortho','offset','small','random']}
 for k in ['random','complement']:np.testing.assert_array_equal(v[k],np.load('pairs.npz')['False'+k])
 np.savez('controls.npz',**v)
