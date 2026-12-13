import csv
s=list(csv.DictReader(open('scores.csv')))
t=list(csv.DictReader(open('tests.csv')))
print('## Next-token perplexity\n\nLower is better. Counts are actual rare suffix targets out of all scored targets.\n')
print('| Panel | Decoder | Rare / targets | A | C | F | U | B | K | N | E | S | H | Hindsight |')
print('|---|---|---:|'+'---:|'*11)
for source in ['ACL','Wikipedia']:
 for model in ['dot','radial']:
  sub={r['arm']:r for r in s if r['source']==source and r['model']==model and r['prefix']=='all'}
  print('|',source,'|',model,'|',sub['H']['rare'],'/',sub['H']['targets'],'|',' | '.join('%.3f'%float(sub[k]['ppl']) for k in [*'ACFUBKNESH','oracle']),'|')
print('\n## Does the hidden summary add value?\n\nBits saved per 1,000 scored bytes. Positive favors H. Brackets give adjusted intervals.\n')
print('| Source | Decoder | Control | Saving | Favorable starts |')
print('|---|---|---|---:|---:|')
for r in t:print('|',r['source'],'|',r['model'],'|',r['control'],'|','%.4f [%.4f, %.4f]'%tuple(float(r[k]) for k in ('estimate','lo','hi')),'|',r['wins'],'/ 9 |')
