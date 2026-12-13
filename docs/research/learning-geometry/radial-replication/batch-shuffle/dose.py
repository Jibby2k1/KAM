"""Analyze scheduled learning rates independently of model outcomes."""
import math,csv,numpy as np
from schedules import relative
def rate(j):
 if j<32:return .002*(j+1)/32
 if j<512:return .0011+.0009*math.cos(math.pi*(j+1-32)/480)
 if j<1024:return .00011+.00009*math.cos(math.pi*(j+1-512)/512)
 return .00011+.00009*math.cos(math.pi*(j+1-1024)/1024)
def main():
 rows=[]
 for arm,start in [('E',128),('L',640)]:
  v=np.array([rate(j) for j in range(start,start+384)])
  for order in range(4):
   # Position j after intervention receives the batch formerly at p[j].
   p=relative(order)
   rows.append(dict(arm=arm,order=order,first=v[0],last=v[-1],rms=np.sqrt(np.mean(v*v)),mean=v.mean(),
        remaining=2048-start-384,rms_reassignment=np.sqrt(np.mean((v-v[p])**2))))
 with open('rates.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Early/late ratios',*(rows[0][k]/rows[4][k] for k in ['mean','rms']))
if __name__=='__main__':main()
