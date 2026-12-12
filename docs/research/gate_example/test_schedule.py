"""Generated-label fixtures with an independently replayed ordinary Adam target."""
import json
import numpy as np
from test_optim import fixture
import optim as o
import schedule as s


def check():
    f, c, d = [fixture(n,i)[0] for n,i in ((4096,0),(1024,32),(1024,64))]
    parent = o.train(f,c)
    old_scores, diag = o.evaluate(d,parent)
    state = s.train(f,c,json.loads(json.dumps(parent)))
    old = dict(scores=old_scores, diagnostic=diag)
    outcomes, drift = s.evaluate(d,state,old)
    assert drift < 1e-12 and state["drift"]["coefficients"] < 1e-12
    for step in o.AGES:
        assert outcomes[str(step)]["losses"]["batch"] == old_scores[str(step)]["losses"]["tuned"]
    worst = max(a["residual"] for t in state["trace"] for a in t["arms"].values())
    assert worst <= 1e-5
    # Also force the largest rate in a generated fixture to stress the actual target range.
    parent["selected"] = "adam100"
    stress = s.train(f,c,parent)
    assert stress["drift"]["relative_rate"] < 1e-6
    assert max(t["target"] for t in stress["trace"]) > .001
    # A strictly negative logit shift has a finite saturation ceiling.
    r,_ = o.dataset(f)
    B = o.Batch(r,f,np.arange(256))
    ray = o.Ray(B,*B.update_inputs(np.zeros(14))[2:])
    for shift, target in ((-np.ones(B.n), 5.), (np.zeros(B.n), .02), (np.ones(B.n), 0.)):
        try:
            s.solve(ray,shift,target)
            raise AssertionError("accepted unreachable, flat, or zero target")
        except ValueError:
            pass
    length, _, _ = s.solve(ray,np.ones(B.n),.0151)
    assert abs(ray.direct(np.ones(B.n),length)/.0151-1) < 1e-7
    print("schedule and selected Adam replay passed", state["drift"], worst, "stress",
          stress["drift"], "largest target", max(t["target"] for t in stress["trace"]))


if __name__ == "__main__":
    check()
