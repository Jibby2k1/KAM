from mask import *
import csv
out=[]
for m,a,s,z,exact,ratios,ok in records():
 both=ok[:,0]&ok[:,1]
 D=1000*(z[:,4,None]-z[:,[6,8]])
 K=1000*(z[:,3,None]-z[:,[5,7]])
 C=D-K
 for name,ids in [('exact',exact),('common',both),('four',ok[:,2])]:
  vals=dict(model=m,arm=a,panel=s,rule=name,n=ids.sum())
  for label,x in [('loss',D),('kl',K),('centered',C)]:
   v=x[ids]
   vals[label]=v.mean()
   vals[label+'_shift']=(v[:,1]-v[:,0]).mean()
   vals[label+'_abs_shift']=np.abs(v[:,1]-v[:,0]).mean()
   vals[label+'_median']=np.median(v.mean(1))
   means=v.mean(1)
   vals[label+'_delete_min']=((means.sum()-means)/(len(means)-1)).min()
   vals[label+'_delete_max']=((means.sum()-means)/(len(means)-1)).max()
  out.append(vals)
  if name=='four':print(m,a,s,ids.sum(),*[round(vals[k],2) for k in ['loss','kl','centered','centered_median','centered_delete_min','centered_delete_max']])
with open('centered.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
