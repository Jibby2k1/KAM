"""Post hoc checks. Fixed donors, without additional significance tests."""
from replay import load
import numpy as np,csv
v=load()
effects=v[:,:,:2,1:]-v[:,:,:2,:1]
parts=np.split(effects.mean((0,1,2)),[1024,1281],axis=1)
with open('sensitivity.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['source','metric','donor1','donor2','pooled','min_drop_position','max_drop_position','positive_positions'])
 for source,p in zip(['grants','seattle','long_beach','meetings'],[*(x.mean(1) for x in parts),(parts[1].mean(1)+parts[2].mean(1))/2]):
  for j,metric in enumerate(['cal','logrank']):
   d=p[:,:,j]
   x=d.mean(0)
   leave=(x.sum()-x)/7
   w.writerow([source,metric,*d.mean(1),x.mean(),leave.min(),leave.max(),(x>0).sum()])
