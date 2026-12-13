from mask import *
import csv
out=[]
for m,a,s,z,exact,ratios,ok in records():
 c=ok[:,0]&ok[:,1]
 q=ok[:,2]
 cost=1000*(z[:,4,None]-z[:,[6,8]])
 shift=cost[:,1]-cost[:,0]
 change=(cost[:,0]*cost[:,1]<0)
 row=dict(model=m,arm=a,source=s,n=len(z),exact=exact.sum(),first=ok[:,0].sum(),other=ok[:,1].sum(),common=c.sum(),moved=(ok[:,0]^ok[:,1]).sum(),four=q.sum(),flips=change[c].sum(),mean_first=cost[c,0].mean(),mean_other=cost[c,1].mean(),mean_abs_change=np.mean(abs(shift[c])),four_effect=cost[q].mean(),min_kl_ratio=ratios[exact].min(),max_kl_ratio=ratios[exact].max())
 out.append(row)
with open('effects.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for k in list(out[0])[3:11]:print(k,sum(r[k] for r in out))
for r in out:print(r['model'],r['arm'],r['source'],*[round(r[k],2) for k in ['mean_first','mean_other','mean_abs_change','four_effect']])
