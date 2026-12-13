"""Read the aggregate probe masses exported from the verified training receipts."""
import numpy as np,csv
x=np.full((2,6,4,7,2,3),np.nan)
for r in csv.DictReader(open('../xpieceheadtime-v1/heads.csv')):
 key=(['dot','radial'].index(r['arch']),int(r['seed'])-50111,int(r['order']),[0,32,128,512,1024,1536,2048].index(int(r['step'])),int(r['layer'])-1,int(r['head']))
 assert np.isnan(x[key])
 x[key]=1-float(r['mass'])
assert np.isfinite(x).all()
