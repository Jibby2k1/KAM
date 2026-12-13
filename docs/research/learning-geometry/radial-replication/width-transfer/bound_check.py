from replay import read,Path
import numpy as np
rows=[]
for p in sorted(Path("receipts").glob("*-ss*.npz")):
 with read(p) as z:
  a=z["sensitivity"]
  assert a.shape==(1024,8)
  rows.append(a)
a=np.concatenate(rows)
assert a.shape==(98304,8)
j=a[:,3]+a[:,6]
assert np.all(j<=a[:,7]/4+1e-9)
print(len(a),"document-fit means passed symmetric KL <= mean squared logit range / 4. Mean J and bound",j.mean(),a[:,7].mean()/4)
