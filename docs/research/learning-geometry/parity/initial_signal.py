"""Conditional population gradient and batch noise at the even-odds initialization."""
from pathlib import Path
import hashlib
import itertools
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent
LAWS=("affine","pair","triple")

def initial(law,records):
    seed=218011+LAWS.index(law)
    gen=np.random.Generator(np.random.PCG64(seed))
    init=gen.random((512,31))*(2/math.sqrt(3))-1/math.sqrt(3)
    digest=hashlib.sha256(init.astype("<f8").tobytes()).hexdigest()
    assert digest==records["initial_hash"][law]
    u=init[:,:24].reshape(-1,8,3)
    b=init[:,24:]
    r=np.array(list(itertools.product((-1.,1.),repeat=3)))
    x,y,h=r.T
    f={"affine":x,"pair":x*y,"triple":x*y*h}[law]
    result={}
    for name,width,nbias in (("candidate",7,4),("zero",7,0),("unbiased8",8,0),
                             ("allbias",7,7),("mlp",7,7)):
        z=u[:,:width]@r.T
        z[:,:nbias]+=b[:,:nbias,None]
        hidden=z/(1+np.exp(-z))
        projection=(hidden*f).mean(-1)
        true_gradient=-.4*projection
        # Cross-check the coefficients from the public aggregate.
        power=(((hidden*(x*y*h)).mean(-1))**2).mean()
        for opt in ("sgd","adam"):
            recorded=records["cells"][law][opt]["0"][name]["power"]
            np.testing.assert_allclose(recorded,power,atol=1e-14,rtol=0)
        p=.5+.4*f
        mu=((.5-p)*hidden).mean(-1)
        second=.25*(hidden**2).mean(-1)
        np.testing.assert_allclose(mu,true_gradient,atol=1e-14,rtol=0)
        # Sum over units before averaging across the 512 stream initializations.
        signal=np.sqrt((mu**2).sum(1).mean())
        noise=np.sqrt((second-mu**2).sum(1).mean()/32)
        if law=="triple" and nbias==0:assert signal<1e-15
        result[name]=dict(rms_gradient=float(signal),rms_noise=float(noise),
                          ratio=float(signal/noise),triple_power=float(power))
    return result

if __name__=="__main__":
    records=json.loads((HERE/"ODD.json").read_text())
    rows={law:initial(law,records) for law in LAWS}
    (HERE/"SIGNAL.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for law,data in rows.items():print(law,{k:round(v["ratio"],5) for k,v in data.items()})
