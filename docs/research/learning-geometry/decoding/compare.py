"""Compare each aggregate table to the archived version in its original order."""
from pathlib import Path
import csv,math
def verify():
 root=Path(__file__).resolve().parent
 for name in ['reader/means.csv','reader/contrasts.csv','kernel/summary.csv','kernel/controls.csv','kernel/limit.csv']:
  worst=0.
  with open(root/name,newline='') as f,open(name,newline='') as g:
   for n,(a,b) in enumerate(zip(csv.reader(f),csv.reader(g),strict=True)):
    for x,y in zip(a,b,strict=True):
     if x==y:continue
     delta=abs(float(x)-float(y))
     if not (math.isfinite(delta) and delta<1.e-7):raise ValueError((name,n,x,y))
     worst=max(worst,delta)
  print(name,n,'rows. Maximum absolute difference',worst)
if __name__=='__main__':verify()
