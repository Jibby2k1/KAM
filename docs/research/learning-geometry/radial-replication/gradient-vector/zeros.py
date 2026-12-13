from analysis import *
rows=[]
for a in names[:-1]:
 for s in range(46101,46110):
  with read(Path('.'),f'radial-{s}-{a}.npz') as d:
   g=d['geometry'].astype(float)
   counts=np.rint(g[:,5:8]*14400).sum(0).astype(int)
   rows.append(dict(arm=a,seed=s,zero_x=counts[0],zero_y=counts[1],zero_key=counts[2],total=len(g)*14400))
save('zeros',rows)
