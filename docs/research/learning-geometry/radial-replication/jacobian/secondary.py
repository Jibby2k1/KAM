"""Exploratory simple contrasts under each fixed inference rule."""
import csv
from replay import *
from infer import resample
x,y=load()
d=[];labels=[]
for i,arch in enumerate(['dot','radial']):
 for e,rule in enumerate(['S','C']):
  a=x[:,:,i,:,:,e,:,0]
  ss,sc,cs,cc=[a[:,:,f,b] for f,b in np.ndindex(2,2)]
  for label,delta in [('CS-SS',cs-ss),('CC-SC',cc-sc),('SC-SS',sc-ss),('CC-CS',cc-cs)]:
   d.append(delta);labels.append((arch,rule,label))
 for label,delta in [('refit-minus-fixed',x[:,:,i,0,0,1,:,0]-y[:,:,i,3]),('refit-minus-intact',x[:,:,i,0,0,1,:,0]-y[:,:,i,0])]:
  d.append(delta);labels.append((arch,'C',label))
v=np.stack(d)
lo,hi=np.quantile(resample(v),[.00125,.99875],axis=0)
with open('secondary.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['arch','inference','contrast','estimate','lo','hi'])
 for j,label in enumerate(labels):w.writerow([*label,v[j].mean(),lo[j],hi[j]])
