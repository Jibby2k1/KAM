import csv
def table(s):return list(csv.DictReader(open(s+'.csv')))
tests=table('tests')
margin=table('margins')
def gate(labels,direction):
 rows=[t for t in tests if t['contrast'] in labels]
 assert len(rows)==2
 starts={i for i in range(6) if all(float(r['estimate'])*direction>0 for r in margin if r['axis']=='start' and r['contrast'] in labels and int(r['index'])==i)}
 orders=all(float(r['estimate'])*direction>0 for r in margin if r['axis']=='order' and r['contrast'] in labels)
 return all(float(t['lo' if direction==1 else 'hi'])*direction>0 for t in rows) and orders and len(starts)>=5
for arch in ('dot','radial'):
 pairs=[[p+arch+'-s'+arch] for p in 'lcb']+[[f'{arch}-L{l}-clamp-'+m for m in ('signed','sham')] for l in (1,2)]
 results=[int(gate(pair,1))-int(gate(pair,-1)) for pair in pairs]
 transfer=results[0]==1 and float(next(r['estimate'] for r in tests if r['contrast']==pairs[0][0] and r['metric']=='cal'))>=.001
 print(arch,'local, clamp, bias, L1, L2',results,'transfer',transfer,'signed mechanism',transfer and results[1:3]==[1,1] and 1 in results[3:])
