"""Diagnostic for paired predictions. Requires synchronized model logits."""
import numpy as np

def split(dot, radial, y):
    d, r = (np.array(z, dtype=np.float64) for z in (dot, radial))
    y = np.asarray(y)
    assert d.shape == r.shape and y.shape == d.shape[:-1]
    assert np.all((0 <= y) & (y < d.shape[-1]))
    assert np.isfinite(d).all() and np.isfinite(r).all()
    def truth(z):
        return np.take_along_axis(z, y[..., None], axis=-1)[..., 0]
    def leading(z):
        v = truth(z)[..., None]
        return (z > v) | ((z == v) & (np.arange(z.shape[-1]) <= y[..., None]))
    def mass(z, a):
        return np.logaddexp.reduce(np.where(a,z,-np.inf), axis=-1)
    def costs(z,a):
        h = mass(z,a)
        return np.stack([h-truth(z),np.logaddexp.reduce(z,axis=-1)-h])
    a, b = leading(d), leading(r)
    da, db, ra, rb = costs(d,a), costs(d,b), costs(r,a), costs(r,b)
    fixed = ((da-ra)+(db-rb))/2
    movement = ((da-db)+(ra-rb))/2
    np.testing.assert_allclose(fixed+movement,da-rb,rtol=0,atol=1e-10)
    np.testing.assert_allclose(movement.sum(0),0,rtol=0,atol=1e-10)
    return fixed, movement

if __name__=='__main__':
    rng = np.random.default_rng(31081)
    for k in (2,4,64,2046):
        d,r = rng.integers(-4,5,(2,128,k)).astype(float)
        y = rng.integers(k,size=128)
        f,m = split(d,r,y)
        def loss(z):
            return np.logaddexp.reduce(z,axis=-1)-z[np.arange(128),y]
        np.testing.assert_allclose(f.sum(0),loss(d)-loss(r),atol=1e-10)
        np.testing.assert_allclose(split(r,d,y),[-f,-m],atol=1e-10)
        np.testing.assert_allclose(split(d+20,r-35,y),[f,m],atol=1e-10)
        np.testing.assert_allclose(split(d,d*2,y)[1],0,atol=1e-10)
    print('512 synthetic examples including ties. Loss, symmetry, shifts and fixed ranking passed.')
