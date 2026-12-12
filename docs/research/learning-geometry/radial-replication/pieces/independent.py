from pieces import *
def check(x,n):
 l=np.load(n+'-span.npy')
 r=repeat(x,l)
 alphabet={}
 for k,i in json.loads(Path('../xbyte-neural-v1/stream.json').read_text())['model']['vocab'].items():
  if i>=2:alphabet[i-2]=bytes(ord(c)-256 for c in k)
 rng=np.random.default_rng(18003)
 checked=0
 for j in rng.choice(len(x),256,replace=False):
  t=list(x[j]);a=[alphabet[v] for v in t]
  for i in range(150):
   b=a[i].rstrip(b' \r\t\n')
   L=int(b.isalpha())
   if L:
    while L<5 and L<=i and a[i-L].isalpha():L+=1
   if L<2 or 2*(L-1)>i:L=0
   assert L==l[j,i]
   if L:
    vals=[t[k+1] for k in range(L-1,i-15) if t[k-L+1:k+1]==t[i-L+1:i+1]]
    m=0 if not vals else 1+int(vals[-1]==t[i+1])+2*int(max(vals)!=min(vals))
    assert m==r[j,i]
    checked+=1
 print(n,checked)
for n,x in sources():
 if not n.endswith('fit'):check(x,n)
