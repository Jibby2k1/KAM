from inventory import *
import numpy as np
panel=np.load('panel.npz');y=np.load('labels.npz')['first']
answers=[];recent=[];suffix={};dist=[]
for i,(xs,ls) in enumerate(zip(panel['x'],panel['length'])):
 for k,(row,l) in enumerate(zip(xs,ls)):
  text=b''.join(vocab[j] for j in row[:l]).decode()
  key=re.search('The value of (.+) is $',text)[1]
  fields=re.findall(r'^(\w+) = ([01]);$',text,re.M)
  assert len(dict(fields))==4
  gold=int(dict(fields)[key]);assert gold==(y[i]^(k&1)^((k>>2)&1))
  answers.append(gold);recent.append(int(fields[-1][1]))
  suffix.setdefault(tuple(row[l-16:l]),[]).append(gold)
  for flag in [4,2]:
   z=xs[k^flag];assert ls[k^flag]==l and sorted(row)==sorted(z)
   diff=np.flatnonzero(row!=z)
   assert len(diff)==2 and sorted(row[diff])==[48,49]
   dist.append(l-diff[-1]-1)
assert all(np.mean(a)==.5 for a in suffix.values())
print('lookup',len(answers),'suffix classes',len(suffix),'maximum suffix accuracy 0.5','nearest',np.mean(np.equal(answers,recent)),'min retained',min(dist))
print('max suffix/digit quartet success 0, exact lookup 1')
