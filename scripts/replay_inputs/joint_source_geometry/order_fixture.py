"""Causal paired order fixture with matched two-parameter logistic readouts."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def build(seed, n, minimum, maximum):
    rng=np.random.default_rng(seed)
    # Use balanced orientation and shared summands for each counterpart.
    center=rng.normal(0,.6,size=n)
    gap=rng.uniform(minimum,maximum,size=n)
    p=np.column_stack((center-gap/2,center+gap/2))
    return np.concatenate((p,p[:,::-1])),np.repeat((1.,0.),n)


def encode(x, keep_order):
    if keep_order:
        # The sum-matched contrast between a leaky state and its reversed sham.
        feature=(.5*x[:,0]+x[:,1])-(x[:,0]+.5*x[:,1])
    else:
        feature=(x[:,0]+x[:,1])/2
    return np.column_stack((np.ones(len(x)),feature))


def fit(x,y):
    def loss_gradient(w):
        s=x@w
        p=expit(s)
        return np.mean(np.logaddexp(0.,s)-s*y)+.005*(w@w)/2, x.T@(p-y)/len(y)+.005*w
    result=minimize(loss_gradient,np.zeros(x.shape[1]),jac=True,method="BFGS",
                    options={"gtol":1e-9})
    assert result.success
    return result.x


if __name__=="__main__":
    a,y=build(413,4096,.5,1.5)
    b,t=build(229,1024,.1,.45)
    for mode in (False,True):
        x=encode(a,mode)
        w=fit(x,y)
        score=encode(b,mode)@w
        metric=np.mean(np.logaddexp(0.,score)-score*t)
        acc=np.mean((score>0)==t)
        if mode:
            assert acc==1. and metric < .53
        else:
            assert acc==.5 and np.isclose(metric,np.log(2))
        print(f'{["Mean","Ordered recurrence contrast"][mode]}: '
              f'held accuracy {acc:.2%}, held NLL {metric:.5f}, coefficients {w.tolist()}')
