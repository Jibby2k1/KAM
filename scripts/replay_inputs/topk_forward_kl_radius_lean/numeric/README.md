# Exact rational checks for a forward-KL top-k exclusion radius

The input is a finite bank of positive probabilities p and a target t. For any chosen rival set S of size k, the exclusion constraints are q_j ≥ q_t for j in S. The unique level m solves

```text
m + sum_{j in S} max(0, m - p_j) = p_t.
```

The left side is continuous and strictly increasing for positive m. At zero it is zero, and at p_t it is at least p_t. The projection changes the target to m, raises the members of S with p_j < m to m, and leaves every other coordinate fixed. This preserves total mass exactly.

For the fixed set, let α_j = 1 − p_j/q_j for j in S at the projected q. Then α_j ≥ 0 and α_j(q_j − q_t) = 0. The ratios p_j/q_j are 1 for every untouched rival and 1 − α_j on S. The target ratio is 1 + Σα_j. For any feasible v, applying −log(x) ≥ 1−x to v_i/q_i gives

```text
D(p || v) − D(p || q) >= sum_{j in S} α_j (v_j − v_t) >= 0.
```

Equality forces every ratio v_i/q_i to be one, so the fixed-roster optimum is unique. For the global optimum choose the k largest original rival probabilities. When an outside rival is stronger by p than an in-set rival, the former can replace the latter. Swap their q values if needed to keep the exclusion feasible. The original minus swapped KL is (p_out − p_in) log(q_in/q_out) ≥ 0. Repeating the exchange yields the strongest roster without increasing KL. When rivals tie by p, distinct global optimal q values are possible, even when each roster has a unique optimal level.

Stable ordinal ties can keep the target in the weak optimum or exclude it there. An arbitrarily small transfer from t to all selected rivals makes every comparison strict. Continuity gives the same infimum for stable or strict exclusion. The projection radius is zero for a target already cut and can also be zero for a retained target tied at the cutoff.

## Rare mass and score geometry

When p = (1−ε−ε², ε, ε²), target equal to ε and k=2, the cutoff logit gap is log(1/ε) and the exclusion radius is at most ε log 2. A large gap can coexist with an arbitrarily small radius even with three fixed candidates. The fixed-gap family (1−3ε, 2ε, ε) has gap log 2 and exact radius ε log(32/27). More generally the projection radius is the affected pool mass times the KL of its original conditional probabilities to the uniform distribution. Compare distributions at the same fixed score scale and bank definition.

## Generated validation

```sh
shasum -a 256 -c E609_NUMERIC_STAGE.sha256
python3.11 -B fixture_e609.py | cmp - GENERATED.safe.json
```

The fixture independently enumerates all possible raised subsets and checks exact rational KKT conditions. A simplex-grid search verifies the KL objective order without logs. For rational p_i = a_i/N this order follows exactly from the likelihood product Π q_i^a_i. Other controls check the strongest-rival exchange, strict positive-grid approaches, signed ordinal tie examples, and the entropy decomposition on ten high-precision generated examples. The companion [E611 prospect](PROSPECTIVE_E611.md) specifies a possible archived-score robustness summary. No native array or outcomes were used.
