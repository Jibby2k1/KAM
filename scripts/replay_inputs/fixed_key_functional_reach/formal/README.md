# Fixed-key softmax and observable reach

The keys are exactly (+e_1,-e_1,+e_2,-e_2) and every key is visible. For a
strictly positive normalized row (p), write
[
s=p_{x+}+p_{x-},qquad b=p_{y+}-p_{y-},qquad a=p_{x+}-p_{x-}.
]
The two visible features are expected values of the fixed key attributes
((1,1,0,0)) and ((0,0,1,-1)). The signed (x) moment (a) is free when
matching just these features.

## Reach and exact separation

A freely chosen effective two-dimensional dot query with those keys and no
added key bias can match ((s,b)) exactly if and only if
[
0<s,qquad |b|<1-s,qquad g(s,b):=2s-1+b^2ge0.
]
E688 proved exact row realizability from equal antipodal pair products.
On this two-feature slice, the identity
[
g(s,b)=a^2+4(p_{x+}p_{x-}-p_{y+}p_{y-})
]
reduces equal products to choosing (a^2=g(s,b)). The feasible-domain
conditions make (a=sqrt{g(s,b)}) a strictly positive-row construction.
The formal proof uses E688's explicit paired-row construction and exact
softmax realization. A positive target with (a=0) and smaller (x)-pair
product lies outside this region.

For a target in the positive-row feature domain with (g(s,b)<0), every
reachable ((s',b')) obeys
[
-g(s,b)le 2|s'-s|+2|b'-b|.
]
The (L^1) distance lower bound is exact. Set (b'=b) and
(s'=(1-b^2)/2). This point is reached by a finite query and gives distance
(-g(s,b)/2). The package makes no Euclidean projection claim.

## Exact radial example

For (M=operatorname{diag}(2,1)), query (e_2) and the same keys, radial
squared-distance logits are ((-3/2,-3/2,0,-2)) in the above key order. The
ranking, including its tie, is the same as that of the ordinary dot query
(e_2), whose logits are ((0,0,1,-1)). After normalization the radial
(x)-pair product is exactly (e^{-1}) times the (y)-pair product and
(a=0). Therefore its two visible features cannot be reproduced by any
finite effective dot query on these keys. This is a constrained fixed-bank
statement. Re-encoding the keys, permitting independent key biases, changing
the mask or scoring a different set of observables changes the question.

## Replay

Compile with Lean 4.23.0 at commit
`50aaf682e9b74ab92880292a25c68baa1cc81c87` and a built Mathlib 4.23 checkout at
`37df177aaa770670452312393d4e84aaad56e7b6`. The imported E688
`AntipodalFit.lean` is recompiled from exact source at SHA-256
`451bac06c4872314705d0df62310f99dca364e6b0589c8f934c33731b833b0ea`.
The runner verifies all package digests and checks all 12 declarations with
warnings as errors and the standard Lean axiom set.

```sh
sh check.sh "$mathlib" "$lean" "$e688/AntipodalFit.lean" "$python311"
```
