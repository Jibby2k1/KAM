import numpy as np
j=np.arange(1024)
lr=np.where(j<32,.002*(j+1)/32,np.where(j<512,.0011+.0009*np.cos(np.pi*(j+1-32)/480),.00011+.00009*np.cos(np.pi*(j+1-512)/512)))
for a in [0,384,896]:
 print(a+1,'sum, mean, energy',lr[a:a+128].sum(),lr[a:a+128].mean(),(lr[a:a+128]**2).sum())
print('early / late sum',lr[:128].sum()/lr[-128:].sum())
