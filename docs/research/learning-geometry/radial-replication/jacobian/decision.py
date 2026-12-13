import csv
def rows(f):return list(csv.DictReader(open(f+'.csv')))
tests=rows('tests')
margins=rows('margins')
def passes(labels,d):
 r=[t for t in tests if t['contrast'] in labels]
 m=[t for t in margins if t['contrast'] in labels]
 assert len(r)==len(labels) and len(m)==10*len(labels)
 if not all(d*float(t['estimate'])>=.001 and d*float(t['lo' if d==1 else 'hi'])>0 for t in r):return False
 if not all(d*float(t['estimate'])>0 for t in m if t['axis']=='order'):return False
 return sum(all(d*float(t['estimate'])>0 for t in m if t['axis']=='start' and int(t['index'])==i) for i in range(6))>=5
def show(name,labels):
 print(name,'positive' if passes(labels,1) else 'negative' if passes(labels,-1) else 'unresolved')
for t in tests:show(t['contrast'],[t['contrast']])
for kind in ('forward','backward','interaction','advantage','both-intact','both-interaction'):
 show('joint-'+kind,[t['contrast'] for t in tests if t['contrast'].split('-',1)[1].split('-',1)[-1]==kind and 'both' not in t['contrast'] or t['contrast'].endswith('-'+kind) and kind.startswith('both')])
