"""Post-hoc analytic bounds from four previously aggregated scalars. No model calls."""
from decimal import Decimal as D, localcontext
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ZERO=D(0)
ONE=D(1)

def bounds(S,E,F,J):
    """Inputs in nats. Stationary point enclosure on [0,1] and excess in nats."""
    U=(S-E)/8
    L=4*J-2*U
    center=3*F/2-(S+E)/4
    assert S>E and U>=J>=ZERO
    answer=dict(U=U,J=J,L=L,center=center,end=E)
    for name,radius,cap in [('series',4*(U-J),2*J),
                            ('derivative',2*(U-J),1-(-2*J).exp())]:
        lo,hi=center-radius,center+radius
        x=dict(moment_upper=cap,slope_low=lo,slope_high=hi)
        # A strictly interior empirical optimum to the right of one half
        # requires a positive midpoint derivative and a negative terminal slope.
        if lo>0 and 2*L>hi and E<0:
            zlo=lo/(2*cap+lo)
            zhi=min(ONE,hi/(2*L-hi))
            assert 0<zlo<=zhi<=1 and 0<L<=cap
            # Integrate envelopes. No empirical blend is evaluated here.
            upper=hi*zhi/2-L*(zhi-(1+zhi).ln())
            lower=lo*zlo/2+cap*(zlo+(1-zlo).ln())
            assert ZERO<lower<=upper
            x.update(z_min=zlo,z_max=zhi,peak_weight_min=(1+zlo)/2,peak_weight_max=(1+zhi)/2,
                     extra_gain_min=lower,extra_gain_max=upper)
        answer[name]=x
    return answer

def aggregate(point):
    S,E,F,J=[D(str(point[k]))/1000 for k in ('slope_start','slope_end','peak_vs_learned','jensen_gap')]
    estimate=bounds(S,E,F,J)
    def units(d):
        return {k:float(x*1000 if k.startswith(('slope_','extra_gain_')) else x) for k,x in d.items()}
    return dict(exploratory=True,panel='The Appendix',units='slope and extra_gain in millinats per token, moments and weights dimensionless',
                lower_second_moment=float(estimate['L']),series=units(estimate['series']),
                derivative=units(estimate['derivative']))

def main():
    with localcontext() as ctx:
        ctx.prec=60
        data=json.loads((HERE/'MIDPOINT.json').read_text(),parse_float=D)
        result=aggregate(data['point'])
        result['per_seed']=[aggregate({k:v[i] for k,v in data['per_seed'].items()})['derivative'] for i in range(3)]
        result['scope']='Deterministic bounds for these observed forecast pairs, without blend selection or inference on an unseen source.'
        p=HERE/'REFINEMENT.json'
        txt=json.dumps(result,allow_nan=False,indent=2,sort_keys=True)+'\n'
        if p.exists():assert p.read_text()==txt
        else:
            with p.open('x') as f:f.write(txt)
        print(txt)
if __name__=='__main__':main()
