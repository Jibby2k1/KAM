"""Recompute aggregate checks from released tables. No network or packages required."""
from pathlib import Path
from math import exp, log, isclose
from statistics import mean
from collections import Counter
import csv

root = Path(__file__).resolve().parent
def rows(name):
    with (root / (name + '.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))

def close(x, y):
    if not isclose(float(x),float(y),abs_tol=1e-12,rel_tol=1e-11):
        raise ValueError((x,y))

def proofs():
    for d,n in [('proof',44),('bound',21)]:
        report=(root / d / 'audit.log').read_text()
        assert report.count('depends on axioms:')+report.count('does not depend on any axioms')==n
        assert 'sorryAx' not in report
    c=2/3*(1/(1+exp(-1))-.5)
    assert round(100/(1+exp(2*c)),2)==42.36
    assert round(log((1+exp(2*c))/2),4)==.1659
    print('65 Lean audit entries and the external example checked.')

def gradient():
    assert max(float(r['fit_role_grad']) for r in rows('checks'))<4.66e-16
    for family,value,positive in [('Fit',.991,6),('Web',.576,2),('Technical',.525,3)]:
        def panel(file):
            return [r for r in rows(file) if (r['site'],r['arm'],r['step'])==(family,'narrow','32')]
        z,=[r for r in panel('angles') if r['pair']=='LN']
        assert round(float(z['cosine_mean']),3)==value
        p,=[r for r in panel('probes') if r['direction']=='N']
        assert int(p['positive_step_positive'])==positive
    print('Gradient directions and intervention signs checked.')

def scores():
    for key,num in [('targets',67927),('depth3',1199),('present',90),('depth6',529)]:
        assert sum(int(r[key]) for r in rows('fixed'))==num
    table={r['arm']:r for r in rows('scores') if r['site']=='Pooled'}
    for row in table.values():
        close(row['perplexity'],exp(float(row['nll'])))
        close(float(row['target_saved'])*67927,float(row['bpb_saved'])*201024*log(2))
    assert .00018458<float(table['lower']['bpb_saved'])<=float(table['upper']['bpb_saved'])<.00018460
    hit,=[r for r in rows('strata') if (r['site'],r['kind'],r['level'])==('Pooled','target','present')]
    assert round(100*float(hit['upper_contribution'])/float(table['upper']['eligible_saved']),1)==66.5
    print('Coverage, concentration and pooled oracle bracket checked.')

def decisions():
    records=rows('summary')
    assert len(records)==72
    for r in records:
        close(r['ppl'],exp(float(r['nats'])))
        close(r['base_ppl'],exp(float(r['base_nats'])))
        for key in ['q','r']:
            close(float(r[key+'_gain'])+float(r[key+'_cost']),r[key+'_align'])
    flags=Counter()
    for r in rows('contrasts'):
        v=[float(r['s'+str(i)]) for i in range(7311,7317)]
        close(mean(v),r['mean'])
        assert sum(x>0 for x in v)==int(r['positive'])
        result='unresolved'
        for sign,k,h,label in [(1,'lo','min','gain'),(-1,'hi','max','harm')]:
            lim=[float(r[k+'_'+s]) for s in ['source','cell']]
            lim += [float(r[h+'_'+s]) for s in ['source','cell','block']]
            if sign*mean(v)>=.001 and sum(sign*x>0 for x in v)>=5 and all(sign*x>0 for x in lim):
                result=label
        assert result==r['decision']
        flags[result]+=1
        tab={z['read']:z for z in records if (z['arm'],z['site'])==(r['arm'],r['family'])}
        def diff(key,left='same',right='other'):
            return float(tab[left][key])-float(tab[right][key])
        comparisons=dict(ref_gain=diff('r_gain'),query_gain=diff('q_gain'),
            ref_align=diff('r_align'),query_align=diff('q_align'),
            ref_minus_query=diff('r_align')-diff('q_align'),
            sham_ref=diff('r_align','next','previous'),
            excluded_base=float(tab['excluded']['q_gain']),
            excluded_init=diff('q_gain','excluded','initial'))
        close(comparisons[r['effect']],r['mean'])
        if r['effect']=='sham_ref':assert abs(mean(v))<.001
        if result=='harm':assert (r['family'],r['effect'])==('Technical','excluded_init')
        if result=='gain':assert r['effect'] in ('ref_align','ref_minus_query','ref_gain')
    assert flags==Counter(gain=12,harm=2,unresolved=18)
    print('72 scoring summaries and 32 decisions checked.')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    proofs()
    gradient()
    scores()
    decisions()
