# Order, probability and finite dot width

On a common visible rectangle, subtract the score of one reference key from every row. For radial attention with fixed positive-definite metric \(M\), the difference to key \(k\) is \(q^{\mathsf T}M(k-k_0)-(k^{\mathsf T}Mk-k_0^{\mathsf T}Mk_0)/2\), up to a common positive bandwidth factor and a known bias difference. A shared width-\(d\) dot factorization has anchored rank at most \(d\). In the radial factorization the energy-difference row contributes one more rank exactly when the queries affinely span the query space, the key differences span the key space, and the keys lie on no common \(M\)-sphere. Isotropic metrics on unit keys satisfy the sphere condition. With anisotropic metrics, Euclidean unit length can coexist with the extra direction. [Lean theorem and exact rank fixtures](formal/README.md) · [Yang et al. on log-probability rank and dot width](https://arxiv.org/abs/1711.03953)

Four unit keys and three unit queries give an anchored determinant of −8 and rank three. The diagonal dot ordering and all ties agree on the same comparisons. The exact generated fixture derives an unconditional squared probability discrepancy of at least \(1/580800\) against every free width-two dot array on the complete bank. The summed forward KL is at least \(1/1161600\) nats. These conservative bounds use the registered probability floor \(1/220\), a strict centered Gram eigenvalue floor \(1/3\), and Pinsker's inequality. Exact matrix arithmetic checks the inputs to this argument. The formal package machine-checks the rank, ordering and factorization separation. [Registered design and derivation](PROSPECTIVE_E687.md) · [Exact receipt](generated-exact.safe.json)

The CPU implementation probe uses the actual KAM pairwise scorer. A dot factorization with an extra unnormalized key-energy coordinate reproduces its whole probability table to the observed precision. Isotropic radial falls to rank two. The probe's unfit, scaled stock dot arm uses a different score convention from the exact anisotropic linear-part baseline. Under the exact convention, separately refitting each query against the original four fixed keys lowers summed KL from 0.078662 to 0.041789 nats and preserves all rankings. This optimum uses the fixed keys. The exact rank separation allows the keys to vary. [Implementation receipt](generated-torch.safe.json) · [Fixed-key fit](../antipodal_attention_fit/README.md)

The full-table conclusion uses a common visible rectangle. Within that rectangle extra simultaneously visible keys cancel from the reference log odds, and an independently prescribed relative bias can be subtracted. The fixture also constructs a mask with just one pair visible per row where scalar dot reproduces all observed ratios. The proof applies to exact head probabilities for the stated finite inputs.

## Replay

Run from this directory with Python 3.11. The implementation probe also requires the repository's Python dependencies.

```sh
python3.11 exact_e687.py | cmp - generated-exact.safe.json
python3.11 torch_e687.py --repository ../../.. | cmp - generated-torch.safe.json
```

Use [the formal checker](formal/README.md#interpretation-and-replay) with the pinned Lean and Mathlib build.
