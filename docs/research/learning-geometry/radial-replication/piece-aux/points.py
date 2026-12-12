import sys,math,csv
import numpy as np
from analyze import load,export
phase=sys.argv[1];values,_=load(phase)
rows=[]
for (model,src,step,a),v in values.items():
 if step!=2048 or a not in 'BFT':continue
 b=values[model,src,step,'B']
 p=(np.load('../xpiecefresh-v1/'+src.lower()+'-span.npy')>1).mean()
 H=-(p*math.log2(p)+(1-p)*math.log2(1-p))
 for i,obs in enumerate(v):
  rows.append(dict(model=model,source=src,arm=a,start=i+1,bits=H-obs[:,2].mean()/math.log(2),saving=(b[i,:,0]-obs[:,0]).mean()*1000))
export(phase+'-points.csv',rows)
