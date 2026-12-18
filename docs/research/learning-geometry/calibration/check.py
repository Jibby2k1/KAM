"""Independent check using the original derivative and log loss. No data inputs."""
from math import exp, log, log1p
from pathlib import Path

def k(x):
    return exp(-2*x*x)

def ce(r, p):
    return -r*log(p)-(1-r)*log1p(-p)

def grad(q, p):
    return (p-q)/(p*(1-p)) + .4*((1-q)*p*k(p)-q*(1-p)*k(1-p))

def loss(q, p):
    return ce(q,p)+.1*(1-(1-q)*k(p)-q*k(1-p))

def best(q):
    left, right = 0., 1.
    for _ in range(60):
        p = .5*(left+right)
        if grad(q,p) < 0:
            left = p
        else:
            right = p
    return .5*(left+right)

def link(p):
    a, b = p*p*(1-p)*k(p), (1-p)*(1-p)*p*k(1-p)
    return (p+.4*a)/(1+.4*(a+b))

def critical(r):
    return (r-link(r))/(2*r-1)

def scenario(r, eta):
    q = eta+(1-2*eta)*r
    p = best(q)
    return q,p,1e6*(ce(r,q)-ce(r,p))

rates = [i/1000 for i in range(1,1000) if i!=500]
max_err=0.
for r in rates:
    t=critical(r)
    assert 0<t<.05
    for eta in (0,t/2,t,.05,.2,.49):
        q,p,gain=scenario(r,eta)
        assert (p-q)*(r-.5)>0
        max_err=max(max_err,abs(link(p)-q))
        if eta == 0:
            assert gain < 0
        if eta == t:
            assert abs(p-r)<1e-14
        else:
            assert ((2*r-1)*(r-p)>0)==(eta>t)
        if eta >= .05:
            assert gain>0
        for other in (.01,.5,.99,q,r):
            assert loss(q,other)-loss(q,p) >= .4*(other-p)**2-1e-14
h=1e-5
slope=(best(.5+h)-best(.5-h))/(2*h)
assert abs(slope-(1+.1*k(.5)))<1e-9
print(f'{len(rates)} rates x 6 noise levels, 5 comparisons per case')
print(f'max |link(p*)-q| = {max_err:.3g}')
print(f'center slope {slope:.9f}, 20% flips {.6*slope:.9f}')
r=.75
lo,hi=0.,critical(r)
for _ in range(46):
    mid=.5*(lo+hi)
    if scenario(r,mid)[2]>0:
        hi=mid
    else:
        lo=mid
print(f'r={r}, sampled gain sign crossing {100*hi:.6f}%, exact recovery {100*critical(r):.6f}%')
print('  flip(%)     observed   optimum     log loss saved (micro-nats)')
for eta in (0,.005,.01,critical(r),.03,.05,.20):
    q,p,gain=scenario(r,eta)
    print(f'{100*eta:9.5f}   {q:.7f}  {p:.7f}   {gain:10.4f}')

def svg():
    navy,soft,teal,orange='#17324a','#576e7c','#007c78','#ac4e17'
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 435" width="920" height="435" role="img" aria-labelledby="title desc">',
       '<title id="title">How noise changes the benefit of sharpening</title>',
       '<desc id="desc">For a true probability of 75 percent, the auxiliary forecast starts above truth. It beats the uncorrected forecast on log loss before it exactly reaches the truth.</desc>',
       '<rect width="100%" height="100%" rx="12" fill="#fcfcfa"/>']
    def text(x,y,t,size=14,color=navy,weight=400,anchor="start"):
        s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{t}</text>')
    def line(x,y,x2,y2,color,style=""):
        s.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="1.25" {style}/>')
    text(32,37,'A forecast can overshoot and still improve log loss',25,navy,700)
    text(32,64,'Population calculation for a true rate of 75%. Both forecasts choose the same class throughout.',16,soft)
    samples=[(i/10000,*scenario(r,i/10000)) for i in range(501)]
    for left,ymin,ymax,indices,ticks in [(82,72.4,76,[1,2],[73,74,75,76]),(548,-200,900,[3],[-200,0,300,600,900])]:
        xx=lambda t:left+t*6600
        yy=lambda v:316-(v-ymin)/(ymax-ymin)*185
        text(left,100,('Forecast probability (%)' if left==82 else 'Log loss saved (millionths of a nat)'),16,navy,700)
        for t in ticks:
            yp=yy(t)
            line(left,yp,left+330,yp,navy if t in (0,75) else "#d5e0e2")
            text(left-9,yp+5,t,13,soft,400,"end")
        for t in range(6):
            text(xx(t/100),341,str(t)+'%',13,soft,400,"middle")
        text(left+165,365,'Symmetric label flips',14,soft,400,"middle")
        for i in indices:
            pts=" ".join(f"{xx(z[0]):.2f},{yy(z[i]*(100 if i!=3 else 1)):.2f}" for z in samples)
            color=orange if i==1 else teal
            s.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="3.2" fill="none"/>')
        idx=critical(r) if left==82 else hi
        midx=xx(idx)
        midy=yy(75 if left==82 else 0)
        line(midx,midy,midx,317,navy,'stroke-dasharray="4,4"')
        s.append(f'<circle cx="{midx}" cy="{midy}" r="5.1" fill="{navy}"/>')
        if left==82:
            text(midx+10,midy-10,f'{100*idx:.2f}% hits truth',14,navy,700)
            text(288,207,'Sharpened',14,teal,700)
            text(217,306,'Observed',14,orange,700)
        else:
            text(midx+4,midy+25,f'{100*idx:.2f}% breaks even',14,navy,700)
            text(716,162,'Helps',14,teal,700)
    text(32,407,'Lean verifies the exact recovery formula. The break-even point here is a numerical estimate for this example.',15,soft)
    s.append('</svg>')
    return '\n'.join(s)+'\n'

if __name__=='__main__':
    import sys
    if '--svg' in sys.argv:
        Path('calibration.svg').write_text(svg())
