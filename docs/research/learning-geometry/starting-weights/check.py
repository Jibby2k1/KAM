from pathlib import Path
import csv,re,math
root=Path(__file__).resolve().parent
def read(name):
 with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def close(a,b):assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),(a,b)
p=read('pairs');v=read('variance');s=read('summary');a=read('anchors')
assert (len(p),len(v),len(s),len(a))==(15,5,5,15)
for j in range(5):
 t=str(j*128);q=v[j];r=s[j];u=[item for item in a if item['step']==t]
 assert len(u)==3 and q['step']==r['step']==t
 close(sum(float(q[k]) for k in ['init','order','interaction']),1)
 close(float(q['total'])*float(q['init'])*3,float(u[0]['energy']))
 close(sum(float(row['x'])**2+float(row['y'])**2 for row in u)/float(u[0]['energy']),float(u[0]['retainedFraction']))
 close(float(r['aligned']),float(u[0]['sameCosine']))
 assert float(r['aligned'])**2<=float(u[0]['retainedFraction'])+1e-10
 for keys in [('init','order','interaction','joint'),('marginalInit','marginalOrder','marginalInteraction','marginalJoint'),('binaryInit','binaryOrder','binaryInteraction','binaryJoint')]:
  close(sum(float(r[k]) for k in keys[:3]),float(r[keys[-1]]))
 if j:
  for k in ['Init','Order']:close(float(r['marginal'+k])/float(r[k.lower()]),float(r['fraction'+k]))
x={r['factor']:float(r['js']) for r in p if r['step']=='512'}
raw=(root/'findings.log').read_text()
values=[float(v) for v in re.findall(r'-?\d+\.\d+(?:e[+-]?\d+)?',raw)]
close(x['init']-x['order'],values[0])
assert len(values)==9 and 0<values[1]<values[0]<values[2] and min(values[3:])>0
print('Endpoint gap in nats',values[0])
print('Retained fraction',u[0]['retainedFraction'])
