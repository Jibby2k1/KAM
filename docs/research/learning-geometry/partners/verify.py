"""Check aggregate means, roles, intervals as decision inputs, and signs. Standard library."""
import csv, math, statistics
from pathlib import Path

def read(name):
    with (Path(__file__).parent/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def verify():
    scores = read('scores.csv')
    roles = read('roles.csv')
    assert len(scores)==204 and len(roles)==36
    sites = ('Godot', 'OpenTelemetry', 'Electron', 'CCOS')
    def close(a,b):
        assert math.isclose(float(a),float(b),abs_tol=2e-12,rel_tol=2e-12), (a,b)
    def index(table,key):
        out={(r['panel' if key=='step' else 'family'],r['arm'],r[key]):r for r in table}
        assert len(out)==len(table)
        for (site,arm,step),row in out.items():
            close(row['saving'],float(row['alignment'])-float(row['cost']))
            if arm!='direct':
                close(row['slope_drop'],0.2*(float(row['alignment'])+float(row['ref_alignment'])))
            if site=='Technical':
                for fld in ['saving','alignment','cost']+(['nats','bpb','accuracy'] if key=='step' else ['ref_alignment']):
                    close(row[fld],statistics.mean(float(out[k,arm,step][fld]) for k in sites))
            if key=='step':
                close(row['ppl'],math.exp(float(row['nats'])))
                close(row['bpb_saved'],float(row['zero_bpb'])-float(row['bpb']))
                if site!='Technical':
                    close(row['bpb_saved'],float(row['saving'])*int(row['eligible'])/math.log(2)/int(row['bytes']))
        return out
    score=index(scores,'step')
    role=index(roles,'role')
    for inc,name,count in [(False,'contrasts.csv',32),(True,'inclusion.csv',16)]:
        rows=read(name)
        assert len(rows)==count
        decisions=[]
        for row in rows:
            fam=row['family']
            if inc:
                def pick(k):
                    r=role[fam,row['arm'],k]
                    u,v=float(r['alignment']),float(r['ref_alignment'])
                    return dict(reference=v,query=u,gap=v-u,gain=float(r['saving']))[row['measure']]
                effect=pick('seen')-pick('left')
                lows=['lo_group','lo_cell','min_group','min_cell']
                highs=['hi_group','hi_cell','max_group','max_cell']
            else:
                def pick(k):
                    return 0 if k=='zero' else float(score[fam,k,'32']['saving'])
                effect=pick(row['rule'])-pick(row['against'])
                lows=['low','min_omit']
                highs=['high','max_omit']
            pairs=[float(row['s'+str(i)]) for i in range(7311,7317)]
            close(effect,row['mean'])
            close(statistics.mean(pairs),effect)
            assert sum(x>0 for x in pairs)==int(row['positive'])
            win=effect>=.001 and all(float(row[k])>0 for k in lows) and sum(x>0 for x in pairs)>=5
            harm=effect<=-.001 and all(float(row[k])<0 for k in highs) and sum(x<0 for x in pairs)>=5
            decision='gain' if win else ('harm' if harm else 'unresolved')
            assert decision==row['decision']
            decisions.append(decision)
        print(name,len(rows),'decisions;',decisions.count('gain'),'positive,',decisions.count('harm'),'negative')
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    verify()
