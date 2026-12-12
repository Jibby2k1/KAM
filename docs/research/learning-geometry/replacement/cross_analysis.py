"""Check the published aggregate. Cluster records are required to refit the paired intervals."""
from pathlib import Path
import math,json
def check(a,b):
    if not math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8):raise ValueError((a,b))

def verify(d):
    for r,p in d['panels'].items():
        for arm,a in p['arms'].items():
            v=a['views']
            g=a['geometry']
            for i in range(6):check(g['total_sq'][i],g['mass_sq'][i]+g['read_sq'][i]+2*g['dot'][i])
            for k,z in v.items():
                check(math.log(z['ppl']),z['nll'])
                check(z['event']+z['conditional'],z['nll'])
                if k in ['RR','RD','DR','DD','donor']:check(z['nll'],.5*(v[k+'1']['nll']+v[k+'2']['nll']))
            c=a['contrasts']
            for k,vv in c.items():
                for s,f in [('nll','loss'),('event','event'),('conditional','conditional')]:
                    check(1000*sum(x*v[j][s] for j,x in d['coefficients'][k].items()),vv[f]['gain'])
                for u in vv.values():check(sum(u['seeds'])/3,u['gain'])
                for j in range(3):
                    def value(q):return vv[q]['seeds'][j]
                    check(value('loss'),value('event')+value('conditional'))
                    for prefix,fraction in [('per_',p['hits']/p['targets']),('per_bank_',p['bank_hits']/p['targets'])]:
                        check(value('loss'),fraction*value(prefix+'hit')+(1-fraction)*value(prefix+'miss'))
            for j in range(3):
                def gain(k):return c[k]['loss']['seeds'][j]
                check(gain('total'),gain('allocation')+gain('readout'))
                check(gain('read_minus_mass'),gain('readout')-gain('allocation'))
                check(gain('total'),(gain('donor1')+gain('donor2'))/2)
                for path in ('readout','allocation'):
                    check(gain(path+'_last')-gain(path+'_first'),gain('interaction'))
                    check(gain(path+'_last')+gain(path+'_first'),2*gain(path))
                for metric in ('total','allocation','readout'):
                    ref=p['arms']['half_real']['contrasts'][metric]['loss']['seeds'][j]
                    check(p['paired'][arm][metric]['seeds'][j],ref-gain(metric))
    def c(k,r='diagnostic'):return d['panels'][r]['arms']['half_real']['contrasts'][k]['loss']
    def basic(k):
        v=c(k)
        return min(v['seeds'])>=.1 and v['interval'][0]>0 and all(c(k,r)['gain']>0 for r in ('apnic','datacite'))
    dependence=basic('total') and all(c('donor'+t)['gain']>0 for t in ('1','2'))
    path={};dominance={}
    for k,sign in [('allocation',-1),('readout',1)]:
        path[k]=dependence and basic(k) and min(c(k+t)['gain'] for t in ('_first','_last'))>0
        req=min(sign*x for x in c('read_minus_mass')['interval'])>0
        dominance[k]=path[k] and req and all(sign*c('read_minus_mass',r)['gain']>0 for r in ('apnic','datacite'))
    specific=dependence
    for k in ('self_real','half_shuffle'):
        def z(r='diagnostic'):return d['panels'][r]['paired'][k]['total']
        specific=specific and min(z()['seeds'])>0 and z()['interval'][0]>0 and all(z(r)['gain']>0 for r in ('apnic','datacite'))
    result=dict(dependence=dependence,paths=path,dominance=dominance,specific=specific)
    if any(d['decisions'][k]!=v for k,v in result.items()):raise ValueError('Inconsistent decisions')
    return result
if __name__=='__main__':
    d=json.loads(Path(__file__).with_name('CROSS.safe.json').read_text())
    print(verify(d))
    for role,p in d['panels'].items():
        for k in ('total','allocation','readout','interaction','donor_vs_removal'):
            v=p['arms']['half_real']['contrasts'][k]['loss']
            print(f"{role} {k} {v['gain']:+.4f} [{v['interval'][0]:+.4f}, {v['interval'][1]:+.4f}]")
