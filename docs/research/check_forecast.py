"""Verify the released evidence using only Python's standard library. No private text required."""
from math import exp, log, isclose
from pathlib import Path
from hashlib import sha256
import json,re
from decoder_teacher_analysis import recheck
ROOT=Path(__file__).resolve().parent
read=lambda k:json.loads((ROOT/(k+'.json')).read_bytes())
def close(a,b):
    if not isclose(a,b,rel_tol=1e-9,abs_tol=1e-10):raise ValueError((a,b))

def main():
    count=0
    for stem,n in [('CueStationary',9),('CueTransport',20),('CueFiniteFisher',25),('CueLawShift',19)]:
        src=(ROOT/(stem+'.lean')).read_bytes()
        audit=(ROOT/(stem+'.audit')).read_text()
        assert sha256(src).hexdigest() in audit and 'sorryAx' not in audit
        uses=re.findall(r'depends on axioms: \[(.*?)\]',audit)
        assert len(uses)==n and all(set(line.split(', '))<={'propext','Quot.sound','Classical.choice'} for line in uses)
        count+=n
    d=read('BLEND')
    assert d['family']==6 and d['draws']==24000 and len(d['checks'])==3
    for source,r in d['panels'].items():
        assert len(r['tests'])==6 and len(r['laws'])==13
        for arm,law in r['laws'].items():
            loss=law['token']['mean']
            close(exp(loss),law['ppl']['geometric'])
            for a,b in [('hit','miss'),('event','conditional')]:
                close(law[a]['mean']+law[b]['mean'],loss)
        for key,row in r['tests'].items():
            a,b=key.split('-')
            for field in ['token','event','conditional','hit','miss']:
                for x,y,z in zip(r['laws'][a][field]['seeds'],r['laws'][b][field]['seeds'],row[field]['seeds']):
                    close(1000*(y-x),z)
            if source=='date':
                assert row['pass'] and not row['reverse']
                assert min(row['token']['seeds'])>=1 and row['token']['adjusted'][0]>0
        geo=r['geometry']['H']
        l,p=[r['tests']['H-'+x]['token']['mean'] for x in ('L','P')]
        close(1000*geo['bonus']['mean'],(l+p)/2)
        close(r['advantage_over_better_mn'],min(l,p))
        if source=='date':
            m,M=[geo[x]['mean'] for x in ('middle','moment')]
            assert geo['start']['mean']>m>0>geo['end']['mean'] and 2*M>m
            lo,hi=m/(2*M+m),m/(2*M-m)
            for a,b in zip(geo['bound']['second_fraction'],[(1+lo)/2,(1+hi)/2]):close(a,b)
            for a,b in zip(geo['bound']['possible_extra_mn'],[500*(m*lo+2*M*(lo+log(1-lo))),500*(m*hi-2*M*(hi-log(1+hi)))]):close(a,b)
    recheck(read('DECODER_TEACHER_RESULTS'))
    t=read('TRANSPORT')['panels']
    f=read('FINITE')
    s=read('SHIFT')
    assert f['decisions']==dict(geometry=True,prediction=False,substitution=False)
    for direction,panels in f['panels'].items():
        for role,z in panels.items():
            a=z['arms']
            ref=t[role]['directions'][direction]['arms']
            close(1000*(a['ols']['nll']-a['refit']['nll']),ref['fullmap']['excess']['mean'])
            for arm,vals in z['fisher_gain_mn'].items():
                for field in ['nll','reference_kl']:
                    if field in vals:close(1000*(a[arm][field]-a['fisher'][field]),vals[field]['mean'])
                close(vals['nll']['mean'],vals['hit']['mean']+vals['miss']['mean'])
            if direction!='forward':continue
            y=z['fisher_gain_mn']['ols']
            q=y['reference_kl']['mean']
            target=y['nll']['mean']
            assert y['reference_kl']['interval'][0]>0 and min(y['reference_kl']['seeds'])>0
            change=s[role]
            close(target-q,change['shift'][0])
            if target<0:close(q/(q-target),change['crossing'])
            h,u,v=[change[k][0] for k in ['hit_rate','per_hit','per_miss']]
            close(u*h+v*(1-h),target)
            close(-v/(u-v),change['rate_needed'][0])
            close(.7*u+.3*v,change['common70'][0])
    print('Verified aggregate arithmetic, decisions and signed decompositions.')
    print(count,'Lean declarations matched source hashes and axiom reports. This check does not recompile Lean.')
if __name__=='__main__':main()
