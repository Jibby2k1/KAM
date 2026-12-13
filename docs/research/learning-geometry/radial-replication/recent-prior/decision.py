import csv
def table(s):return list(csv.DictReader(open(s+'.csv')))
tests=table('tests')
margin=table('margins')
def gate(labels,direction):
 rows=[t for t in tests if t['contrast'] in labels]
 assert len(rows)==2
 starts={i for i in range(6) if all(float(r['estimate'])*direction>0 for r in margin if r['axis']=='start' and r['contrast'] in labels and int(r['index'])==i)}
 orders=all(float(r['estimate'])*direction>0 for r in margin if r['axis']=='order' and r['contrast'] in labels)
 assert len([r for r in margin if r['contrast'] in labels])==20
 return direction*float(next(r for r in rows if r['metric']=='cal')['estimate'])>=.001 and all(float(t['lo' if direction==1 else 'hi'])*direction>0 for t in rows) and orders and len(starts)>=5
out={}
for label in dict.fromkeys(r['contrast'] for r in tests):
 out[label]=int(gate([label],1))-int(gate([label],-1))
 print(label, {1:'positive',0:'unresolved',-1:'negative'}[out[label]])
assert len(out)==14
for label,tests in [('recency',['full-plain','spread-plain']),('plain gain',['full-plain','spread-plain','local-plain']),('signed gain',['clamp','plain','local-ss']),('interaction',['interaction'])]:
 print(label,all(out[f'{a}-{c}']==1 for a in ['dot','radial'] for c in tests))
