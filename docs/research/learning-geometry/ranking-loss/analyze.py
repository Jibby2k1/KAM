import numpy as np,json
d=json.load(open('scores.json'))
last=d['history']['1024']
loss=np.array(last['loss'])
margin=np.array(last['margin'])
wins=(margin>0).sum(-1)
tests=[]
for j,b in enumerate(d['batches']):
 for k,s in enumerate(d['starts']):
  m=loss[:,j,k].mean(1)
  w=wins[:,j,k]
  print(b,s,w,m.round(5))
  if j and k:
   tests.extend([w[1]>=48,min(m[[0,2,3]])-m[1]>.005,w[4]-w[5]>=48,m[5]-m[4]>.005])
print('decision',all(tests),list(map(bool,tests)))
