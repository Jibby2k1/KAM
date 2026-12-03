# Exact BF16 donor-ray arithmetic

The prospect fixes same-family dose responses and a separate affine-null midpoint stencil. This package uses invented coordinate words only. It supplies a mathematical oracle and independent fixtures for a later bounded worker.

## Closest represented midpoint

Finite BF16 values are integers in units of \(2^{-133}\). An exponent band consists of consecutive multiples of a power of two \(s_x\). For endpoints with integer sum \(S=h+d\), find the largest \(x\le S/2\) such that \(x\) is represented and \(S-x\) is represented. In a pair of exponent bands with lattice spacings \(s_x,s_y\), require \(x\equiv0\pmod{s_x}\) and \(x\equiv S\pmod{s_y}\). These have a common residue exactly when the smaller spacing divides \(S\), since both spacings are powers of two. Choose the largest admissible residue in the intersection of the two reflected band intervals. A two-pointer traversal finds the first valid pair in decreasing \(x\). The original endpoints always supply a feasible pair, and per-coordinate minimal jitter minimizes the whole-band squared jitter. Signed zeros are checked separately from real coordinate equality.

If \(h,d,p,q\) are complete represented inputs that share all unedited rows and satisfy \(p+q=h+d\), any affine suffix map \(F\) obeys \(F(p)+F(q)=F(h)+F(d)\). This is stronger than exact projected half-dose. The output of a nonlinear suffix can depend on directions perpendicular to \(d-h\). If a smooth map has Hessian norm at most \(H\) across the symmetric jitter segment, first-order terms cancel and the deviation of the balanced mean from the exact midpoint is at most \(H\|e\|^2/2\), where \(e=(p-q)/2\).

The fixture gives a two-coordinate affine map with exact projected half-dose and a false one-unit single-render chord. The paired affine chord is zero. A quadratic along the genuine ray gives a balanced chord of \(1/4\). A separate quadratic transverse to the ray gives a balanced chord of \(-1\) even though its nominal ray is entirely flat. An exponent-gap case gives different nearest-even BF16 bits when the exact quarter arithmetic is replaced by a split FP32 pipeline.

## Replay

Use Python 3.11 or newer and its standard library.

~~~sh
shasum -a 256 -c E655_PROSPECT.sha256
python3.11 -B fixture_ray_bf16_e655.py | cmp - generated-fixture.safe.json
~~~

The independent check decodes all 65,279 distinct finite BF16 real values. It brute-forces balanced feasibility on 993 fixed endpoint pairs and independently checks all 2,979 interior nearest-even coordinates on those pairs. It does not certify performance of a full-materialization geometry. The package contains no model, role roster, actual hidden state, or native score.

[Prospect and statistical decisions](PROSPECTIVE_E655.md) · [Exact generated receipt](generated-fixture.safe.json)
