from analyze import *
r=list(csv.DictReader(open('tests.csv')))
print('## Paired savings at 2,048 updates\n\nMillinats per target. Positive values favor the first method. Brackets give adjusted intervals.\n')
print('| Model | Target | Balanced vs pooled, raw | Balanced vs pooled, scaled | Scaled vs raw, pooled | Scaled vs raw, balanced | Pooled raw vs no step |')
print('|---|---|---:|---:|---:|---:|---:|')
for i in range(0,len(r),5):
 print('|',r[i]['model'],'|',['Reuters','Reviews','XSum','arXiv','C4'][i//5%5],'|',' | '.join('%.4f [%.4f, %.4f]'%tuple(float(t[k]) for k in ['estimate','lo','hi']) for t in r[i:i+5]),'|')
