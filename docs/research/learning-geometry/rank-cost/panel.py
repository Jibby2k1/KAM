"""Read only corrected public aggregate tables. Positive changes = VK minus O."""
from pathlib import Path
import csv,hashlib
P=Path(__file__).resolve().parent.parent/'source-reversal'
def load(name,pin):
    path=P/name
    assert hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==pin
    with path.open() as f:return list(csv.DictReader(f))
tests=load('tests.csv','6f74aa823c9273a9c9b5b3faab970c261e8ef220ac62a0399399aa1de96e46f8')
scores=load('scores.csv','65e1243f9f5a7c12de9d2e885e2ca11a6801d242a373585a0263dec7daa53d91')
print('panel scorer Δlogrank Δslack ΔNLL projected_low projected_high, all in millinats')
for p in ('manuals','projects'):
    for a in ('dot','radial'):
        match=lambda r:r['panel']==p and r['arch']==a
        t={r['metric']:r for r in tests if match(r) and r['edit']=='V' and r['test']=='keep'}
        s={r['arm']:r for r in scores if match(r) and r['lag']=='31' and r['step']=='mean'}
        for m in ('nll','logrank'):
            assert abs(float(s['VK'][m])-float(s['O'][m])+float(t[m]['estimate']))<1e-11
        n,r=t['nll'],t['logrank']
        loss=-float(n['estimate']);rank=-float(r['estimate'])
        lo=float(r['lo'])-float(n['hi'])
        hi=float(r['hi'])-float(n['lo'])
        print(p,a,*['%+.3f'%(1000*v) for v in (rank,loss-rank,loss,lo,hi)])
