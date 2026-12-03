# E693 Fixed values expose or hide an antipodal probability gap

Order the fixed keys as \(e_x,-e_x,e_y,-e_y\). Let \(p\) be a positive probability row and let \(r\) be its forward-KL optimum when the four keys stay fixed and the dot query is unrestricted. E688 establishes that \(p,r\) have the same two signed moments and that \(r_{x+}r_{x-}=r_{y+}r_{y-}\).

For x-pair mass \(m_x=p_{x+}+p_{x-}\) and signed moments \(a=p_{x+}-p_{x-}\), \(b=p_{y+}-p_{y-}\), use \(4p_{x+}p_{x-}=m_x^2-a^2\) and \(4p_{y+}p_{y-}=(1-m_x)^2-b^2\). The equal-product fit has x-pair mass \((1+a^2-b^2)/2\). Hence
\[
\Delta=m_x(p)-m_x(r)=2(p_{x+}p_{x-}-p_{y+}p_{y-}),\qquad
p-r=\tfrac{\Delta}{2}(1,1,-1,-1).
\]
Each pair's two coordinates change by the same amount because its signed moment stays fixed. For a shared fixed payload \(v\) in any real vector space, the weighted-sum difference is
\[
\mathrm{read}_p(v)-\mathrm{read}_r(v)
=\tfrac{\Delta}{2}(v_{x+}+v_{x-}-v_{y+}-v_{y-}).
\]

- Using the key coordinates as values gives exactly the same output vector \((a,b)\). Any shared affine function of the keys also cancels the gap because both antipodal payloads sum to twice the affine intercept.
- Setting the values to the x-axis indicator \((1,1,0,0)\) gives output difference \(\Delta\). The y-axis indicator and the signed control \((-1,-1,0,0)\) both give \(-\Delta\).
- The largest absolute difference among scalar payloads in \([0,1]^4\) is \(|\Delta|\), the total variation distance. The x-axis indicator attains it. For the positive E688 target and its fixed-key fit, strict forward KL is equivalent to this indicator distinguishing the rows.

## Independent generated check

The fixture uses the E687 reference logits \(q^\top M k-k^\top Mk/2\) with \(M=\operatorname{diag}(1,2)\). It reconstructs the teacher softmax and the best fixed-key dot probabilities with rational outward enclosures.

| Query | Reference x mass | Fitted dot x mass | x-indicator difference |
| --- | ---: | ---: | ---: |
| \(+e_x\) | 0.717841704099 | 0.649442657363 | [0.068399046736, 0.068399046737] |
| \(-e_x\) | 0.717841704099 | 0.649442657363 | [0.068399046736, 0.068399046737] |
| \(+e_y\) | 0.304702748600 | 0.275358522291 | [0.029344226309, 0.029344226310] |

The generated report contains all four row probabilities, both axis masses, individual payload reads, and outward difference intervals. The independent rational sweep checks 495 positive targets and 40,095 bounded payload cases, including explicit positive, negative and zero gaps.

All value comparisons hold the two probability rows, the score paths and the key inventory fixed. This is a value intervention in a four-key weighted-sum model. Its causal statement concerns detectability through that output only. It makes no assertion about where a pretrained head stores information or how later model components would respond.

## Replay

Run the following command with Lean 4.23.0, a built Mathlib v4.23.0 checkout and Python 3.11 or later.

    ./check.sh /absolute/mathlib /absolute/lean /absolute/python3.11

The replay authenticates the inherited E688 proof, compiles with warnings as errors, audits the 12 E693 theorems and reproduces the generated report byte for byte.
