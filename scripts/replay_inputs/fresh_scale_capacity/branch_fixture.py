"""Numerically exercise the algebra linking branch capacity to correct-token probability."""
import numpy as np

rng=np.random.default_rng(593402)
f12,f24,h12,h24,g12,g24=rng.uniform(0,1,(6,512))
p12_12=(1-g12)*f12+g12*h12
p24_12=(1-g12)*f24+g12*h12
p12_24=(1-g24)*f12+g24*h24
p24_24=(1-g24)*f24+g24*h24
interaction=(p24_24-p12_24)-(p24_12-p12_12)
np.testing.assert_allclose(interaction,(g12-g24)*(f24-f12),atol=4e-16,rtol=0)
for out in (p12_12,p24_12,p12_24,p24_24):
    assert (out>=0).all() and (out<=1).all()
print("512 controlled probabilities satisfy the branch interaction within 4e-16.")
