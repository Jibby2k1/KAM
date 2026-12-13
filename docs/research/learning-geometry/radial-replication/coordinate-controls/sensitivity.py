import numpy as np,csv
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('scores.csv')))
data=[]
for r in rows:
 m,a,s=[r[k] for k in ('model','arm','source')]
 z=np.load(f'{m}-48107-{a}.npz')
 num=int(s=='arXiv')
 d=dict(zip(z['fields'],z[f'd128_{num}'][:,0].T))
 ratio=d['f']/d['best']
 data.append(dict(model=m,arm=a,source=s,median_to_mean=np.median(d['f']/d['random']),median_to_selected=np.median(ratio),n_greater=int((ratio>1).sum()),n_matched=int((abs(np.log(ratio))<=np.log(1.25)).sum()),half_relative_error=np.median(abs(d['half']/d['f']-1)),kl_relative_error=np.median(abs(d['kl']/d['f']-1))))
with open('sensitivity.csv','w',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
