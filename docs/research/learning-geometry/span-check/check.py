from pathlib import Path
import math,csv
def read(f):
    with Path(__file__).with_name(f+'.csv').open() as src:
        return list(csv.DictReader(src))
r,s=read('strata'),read('sensitivity')
assert len(r)==18 and len(s)==10
for p in ['wire','bill']:
    rows=[x for x in s if x['panel']==p]
    assert [int(x['length']) for x in rows]==[10,15,20,25,32]
    counts=[int(x['matches']) for x in rows]
    assert counts==sorted(counts,reverse=True) and counts[-1]==0
    for row in rows:
        assert abs(float(row['removal'])+float(row['intact_vs_dot'])-float(row['removed_vs_dot']))<1e-9
    for k in ['removal','intact_vs_dot','removed_vs_dot']:
        groups={q['group']:float(q['mean']) for q in r if q['panel']==p and q['contrast']==k}
        a,b=groups['unmatched'],groups['matched']
        assert abs(a-float(rows[2][k]))<1e-9
        assert abs(b-a-groups['difference'])<1e-9
        assert abs(a+(b-a)*counts[2]/512-float(rows[-1][k]))<1e-9
    print(p,'checked')
