from tapes import *
for n in ['fineweb','c4','arxiv','pubmed']:
 d=np.load(n+'-edit.npz');x=d['x'];s=d['start'];size=d['actual']
 assert np.all(size[0]==size[11]) and np.all(size[1]<=size[0]) and np.all(size[2]>=size[0])
 assert np.all(size[2]-size[1]==size[8]-size[7]+size[10]-size[9])
 for k in [3,4]:
  for i in range(2304):
   for e in range(2):
    def tail(j):
     a=x[j,e,i,s[j,i]:];return a[a>=0]
    assert np.array_equal(tail(0),tail(k))
 print(n,'verified')
assert normalize(b'Fox , cat. OK. 1.2','-both')==b'Fox, cat. OK. 1.2'
assert normalize(b'Fox , cat. OK. 1.2','+both')==b'Fox , cat . OK . 1.2'
