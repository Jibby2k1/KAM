import numpy as np
a=np.load('aggregate.npz')
n=a['counts'].sum(-1)
z=a['sums'].sum(-2)/n[...,None]
assert z.shape==(2,9,3,4,6,2)
print('| Source | Decoder | Input | NLL | Perplexity | Top-1 accuracy |')
print('|---|---|---|---:|---:|---:|')
for j,name in enumerate(['News','PubMed','XSum','arXiv']):
 for i,model in enumerate(['Dot','Radial']):
  for k,arm in enumerate(['Raw','Pooled','Earlier pieces']):
   l,b=z[i,:,k,j,0].mean(0)
   print(f'| {name} | {model} | {arm} | {l:.5f} | {np.exp(l):.3f} | {b:.2%} |')
