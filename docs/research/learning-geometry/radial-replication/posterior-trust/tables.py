import csv
read=lambda name:list(csv.DictReader(open(name+'.csv')))
s=read('summary');t=read('tests');names=dict(zip('wire reviews xsum arxiv c4 books manuals reports external'.split(),'Reuters Reviews XSum arXiv C4 Books Manuals Reports BillSum'.split()))
print('## Perplexity\n\nLower is better. Compare columns within each row. The rare count is the number of actual rare targets.\n')
print('| Source | Decoder | Rare / targets | A odds | C centered | F fixed | P posterior | D delayed |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for r in s:
 print('|',names[r['source']],'|',r['model'],'|',r['rare'],'/',r['targets'],'|',' | '.join('%.2f'%float(r[k]) for k in 'ACFPD'),'|')
print('\n## Posterior savings\n\nPositive values favor P. Units are bits per 1,000 scored bytes with adjusted intervals.\n')
print('| Source | Decoder | vs A | vs C | vs F | vs D |')
print('|---|---|---:|---:|---:|---:|')
for r in s:
 ts=[v for v in t if v['source']==r['source'] and v['model']==r['model']]
 assert ''.join(v['contrast'][1] for v in ts)=='ACFD'
 print('|',names[r['source']],'|',r['model'],'|',' | '.join('%.3f [%.3f, %.3f]'%tuple(float(v[k]) for k in ['estimate','lo','hi']) for v in ts),'|')
