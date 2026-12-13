from replay import load
from infer import contrasts
import csv
import numpy as np
months=np.load('intake/fresh-month.npy')
keys,d=contrasts(*load())
assert months.shape==(d.shape[-1],)
d=d.mean((1,2))
unique=np.unique(months)
print(len(unique),'publication months')
with open('sensitivity.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['contrast','metric','months','min_without_one','max_without_one'])
 for (key,metric),x in zip(keys,d):
  if metric=='cal':
   v=[x[months!=m].mean() for m in unique]
   w.writerow([key,metric,len(unique),min(v),max(v)])
