import numpy as np
from tokenizers import Tokenizer
tok=Tokenizer.from_file('../xbyte-neural-v1/stream.json')
vocab={i-2:bytes(ord(c)-256 for c in k) for k,i in tok.get_vocab().items() if i>=2}
pure={i:v for i,v in vocab.items() if v.isspace()}
spaces={len(v):i for i,v in pure.items() if v==b' '*len(v)}
isws=np.array([i in pure for i in range(2046)])
print('Whitespace token inventory',pure)
x=np.load('../xradial-online-v1/bills.npy')
eligible=[];horiz=[];permuted=[];changed=[];mask=[]
for i,row in enumerate(x):
 m=isws[row]
 t=np.diff(np.r_[0,m,0])
 runs=[(a,b) for a,b in zip(np.where(t==1)[0],np.where(t==-1)[0]) if b-a>=3 and a>=16 and b+12<=len(row) and (~m[b:b+12]).sum()>=8]
 if not runs:continue
 a,b=min(runs,key=lambda ab:(ab[0]-ab[1],ab[0]))
 v=row[a:b]
 y=row.copy()
 y[a:b]=[spaces.get(len(pure[k]),k) for k in v]
 z=row.copy();z[a:b]=np.roll(v,1)
 assert len(b''.join(vocab[k] for k in y))==len(b''.join(vocab[k] for k in row))
 assert np.array_equal(np.sort(z),np.sort(row))
 assert np.array_equal(y[~m],row[~m]) and np.array_equal(z[~m],row[~m])
 assert np.array_equal(z[b:],row[b:]) and np.array_equal(y[b:],row[b:])
 eligible.append([i,a,b]);horiz.append(y);permuted.append(z);changed.append([(row!=y).sum(),(row!=z).sum()]);mask.append(~m[b:b+12])
changed=np.array(changed)
print('Eligible',len(eligible),'of',len(x))
if len(eligible):
 both=changed.min(1)>0
 print('changed horizontal and permutation',(changed>0).sum(0),'both',both.sum(),'edits across both per row',changed[both].mean(0))
 print('non-whitespace targets in intersection',np.array(mask)[both].sum())
 np.savez_compressed('edits.npz',eligible=eligible,horiz=horiz,permuted=permuted,changed=changed,mask=mask,isws=isws)
def category(v):
 if v.isspace():return 0 if b'\n' in v or b'\r' in v else 1
 if any(65<=a<=90 for a in v):return 2
 if any(48<=a<=57 for a in v):return 3
 return 4
np.save('category.npy',np.array([category(vocab[i]) for i in range(2046)]))
