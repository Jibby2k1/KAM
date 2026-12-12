"""Generated fixtures. No protocol seed, source text or held evaluation."""
import torch as T
from whiten import features,run,stats,whitener


def check():
    assert __debug__
    T.manual_seed(333)
    x=T.randn(50,3)@T.tensor([[1.,.8,0.],[0.,.5,.8],[0.,0.,.2]])
    k=T.randn(50,5,3)
    y=T.rand(50,5).softmax(-1)
    X=features(x,k)
    w=T.randn(9,requires_grad=True)
    loss=lambda a: -(y*(X@a).log_softmax(-1)).sum()/len(x)
    g,F=stats(X,(X@w).log_softmax(-1),y)
    T.testing.assert_close(g,T.autograd.grad(loss(w),w)[0])
    T.testing.assert_close(F,T.autograd.functional.hessian(loss,w))
    for mode in range(3):
        P,_=whitener(x,mode)
        b=T.linalg.solve(P,w.view(3,3))
        A=features(x@P,k)
        T.testing.assert_close(X@w,A@b.flatten())
        v,G=stats(A,(A@b.flatten()).log_softmax(-1),y)
        T.testing.assert_close(P.T@g.view(3,3),v.view(3,3))
        pull=T.kron(P.contiguous(),T.eye(3))
        T.testing.assert_close(G,pull.T@F@pull)
        if mode==2:
            T.testing.assert_close(P@v.view(3,3),T.linalg.solve(x.T@x/len(x),g.view(3,3)))
    rows=[run(201,c,"cpu",True) for c in range(9)]
    assert len(set(x["data"] for x in rows))==1
    for c,x in enumerate(rows):
        assert x["budget"]==rows[c-c%3]["budget"]
        if c%3==2:assert x["moment"]["error"]<1.e-10
    print("Passed gradient, model covariance, whitening, pullback and paired budget fixtures.")


if __name__=="__main__":
    check()
