"""Check numerical identities and decisions from aggregate measurements."""
from pathlib import Path
import csv, math
from statistics import mean
from vote import self_test
root=Path(__file__).resolve().parent
def rows(file):
    with (root/(file+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=2e-12),(a,b)

def audit():
    for name,k in [('conditional',66),('centering',24)]:
        log=(root/name/'audit.log').read_text()
        assert 'sorryAx' not in log and log.count('depends on axioms:')+log.count('does not depend on any axioms')==k
    sizes=rows('coverage')
    for key,expected in [('W',16973),('R',16973),('E',1199),('newW',15774),('WC',11435)]:
        assert sum(int(r['queries']) for r in sizes if r['selection']==key)==expected
    base=rows('coverage-scores')
    terms={(r['site'],r['arm']):r for r in rows('votes')}
    assert len(terms)==72
    starts=rows('starts')
    for (s,a),z in terms.items():
        close(z['ppl'],math.exp(float(z['nll'])))
        close(z['saved'],float(z['align'])-float(z['cost']))
        subset=[r for r in starts if r['arm']==a and (s==r['site'] or s=='Technical' and r['site']!='Web')]
        assert len(subset)==(24 if s=='Technical' else 6)
        for k in ['saved','bpb','accuracy','nll','align','cost']:
            close(z[k],mean(float(r[k]) for r in subset))
    for r in base:
        if r['site']!='Pooled' and r['subset']=='W' and r['mode'] in ['W','R']:
            close(r['mean'],terms[r['site'],r['mode']*2]['saved'])
    for r in rows('interactions'):
        close(r['interaction'],sum(w*float(terms[r['family'],k]['saved']) for k,w in [('WW',1),('W0',-1),('0W',-1),('00',1)]))
    assert len(rows('vote-contrasts'))==12
    for z in rows('vote-contrasts'):
        a,b=[terms[z['family'],z[k]] for k in ('arm','vs')]
        close(float(a['saved'])-float(b['saved']),z['saved'])
        close(float(z['hit'])+float(z['miss']),z['saved'])
        starts=[float(z['s'+str(k)]) for k in range(7311,7317)]
        close(mean(starts),z['saved'])
        tag='unresolved'
        for sign,edge,omit,label in [(1,'lo','min','positive'),(-1,'hi','max','negative')]:
            vals=[float(z[k+'_'+edge]) for k in ('source','triple')]+[float(z[omit+'_'+k]) for k in ('source','triple')]
            if min(sign*x for x in vals)>0 and sum(sign*x>0 for x in starts)>=5:
                tag=label
        assert tag==z['sign']
        assert str(tag!='unresolved' and abs(float(z['saved']))>=.001)==z['practical']
    budgets=rows('budgets')
    for z in budgets:
        if z['subset']!='all':continue
        assert float(z['lower_bpb'])<=float(z['upper_bpb'])+1e-14
        if z['comparison']=='original':
            assert float(z['mean_gain_bpb'])>float(z['upper_bpb'])
        else:
            assert float(z['mean_gain_bpb'])<float(z['lower_bpb'])
    route=rows('routing')
    trials={(r['site'],r['mode'],r['arm']):float(r['bpb_saved']) for r in rows('trajectories')}
    assert len(route)==60 and len(trials)==444
    for z in route:
        f,m,k=z['family'],z['mode'],z['objective']
        compare=z['vs']
        if compare=='baseline':
            v=0 if m=='centered' else float(terms[f,'WW']['saved'])
        else:
            v=trials[f,m,compare if compare=='initial' else compare+'_'+k+'32']
        close(z['mean'],trials[f,m,'fixed_'+k+'32']-v)
        assert abs(float(z['mean']))<.001 and z['decision']=='unresolved'
    print('Coverage, vote comparisons, budgets, all 60 learned contrasts and 90 Lean audit entries checked.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable Python assertions')
    self_test()
    audit()
