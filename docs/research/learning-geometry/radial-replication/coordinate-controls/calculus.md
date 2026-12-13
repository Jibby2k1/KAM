# Local curvature and signed loss

For logits l(t), let p = softmax(l(0)), v = l′(0), and K(t) = KL(p || softmax(l(t))). Then K′(t) = (softmax(l(t)) − p)·l′(t). The coefficient multiplying l″ vanishes at zero, leaving K″(0) = E_p[v²] − E_p[v]². The observed class y instead has NLL derivative E_p[v] − v_y. Reversing the direction preserves curvature and reverses this derivative. For two equally probable outcomes the two directions (1,−1) and (−1,1) both have curvature one. For target zero, at distance parameter 0.01 one saves 0.00995 nats and the other costs 0.01005. Any selection rule based solely on curvature misses the sign.

A deterministic NumPy fixture checked this identity on 100 nonlinear maps, including common logit shifts and invertible changes of representation. Maximum absolute finite-difference error was 6.01e−9 or less at step 0.001. This is a numerical check. No Lean or model claim here. Keep both the sensitivity and the signed paired loss in the study. Use a matched pushforward displacement under coordinate changes. Renormalizing after a change of coordinates changes the intervention.

[Check](fixture.py) · [Log](fixture.log)
