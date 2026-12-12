"""Independent orientation and quadrature checks for unit-amplitude predictors."""
import numpy as np


def inputs():
    """The first binding stream, regenerated from its launch seed."""
    r=np.random.default_rng([948603,0])
    theta=(r.random(512)*2*np.pi)[0]
    obs=[]
    for k in range(32):
        z=r.random((16,512,32,6))[:,0,:,:]
        x,y=np.moveaxis((2*(z[...,:2]>.5)-1)*(.5+z[...,3:5]),-1,0)
        obs.append((x-1j*y).ravel()*np.exp(1j*theta))
    points=np.concatenate(obs)
    moment=-np.mean(points**4)
    orientation=np.angle(moment)/4
    # atan maps the line mismatch modulo pi/2 into [-pi/4,pi/4].
    error=np.angle(np.exp(4j*(orientation-theta)))/4
    return points,orientation,error


def risks(degrees,k=4,n=24):
    """Unit amplitude with only angular error. Holds the history term exact."""
    g,w=np.polynomial.legendre.leggauss(n)
    r=1+.5*g
    sign=np.array([-1,1])
    x,y,s,h=[a.ravel() for a in np.meshgrid(r,r,sign,sign,indexing="ij")]
    # The product sign is uniform even conditional on magnitudes.
    w=np.repeat(np.outer(w,w).ravel()/16,4)
    assert abs(w.sum()-1)<1e-12
    a,b=x*y*s,((k*x)**2-(y/k)**2)/2
    target=a+.6*h
    p=1/(1+np.exp(-target))
    phase=np.radians(2*np.asarray(degrees))[:,None]
    q=np.cos(phase)*a+np.sin(phase)*b+.6*h
    return 1000*((np.logaddexp(0,q)-np.logaddexp(0,target)-p*(q-target))@w)


if __name__=="__main__":
    print("First binding stream, absolute angular error in degrees",abs(np.degrees(inputs()[2])))
    degrees=[0,.1,.5,1,2,3,5]
    print("degrees",degrees)
    for k in (1,4):
        values=risks(degrees,k)
        np.testing.assert_allclose(values,risks(degrees,k,48),atol=1e-10)
        print("stretch",k,"excess millinats",values)
