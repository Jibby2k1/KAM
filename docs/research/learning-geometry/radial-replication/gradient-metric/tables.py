import csv
scores=list(csv.DictReader(open('scores.csv')))
print('## Cross-source savings\n\nMillinats per target. Positive means lower loss. The final column gives the change in the correct versus shifted log probability gap for R.\n')
print('| Metric | Decoder | Slice | F | U | T | B | C | P | R | R context gap |')
print('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for t in ['euclidean','fisher']:
 for m in ['dot','radial']:
  for j in ['0','1']:
   r={v['arm']:v for v in scores if v['model']==m and v['metric']==t and v['slice']==j and v['scope']=='cross'}
   print('|',t.title(),'|',m,'|','AB'[int(j)],'|',' | '.join('%+.4f'%float(r[a]['gain']) for a in 'FUTBCPR'),'| %+.4f |'%float(r['R']['context']))
