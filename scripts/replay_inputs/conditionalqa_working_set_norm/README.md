# Verified working-set brackets for ConditionalQA residual norm

E608 measures Frobenius norm in the original E5 coordinates on the same 401 frozen ConditionalQA pairs as E604. It preserves the entire raw exclusive comparison panel and the common margin floors of 0 and 0.1. The upper certificates use target labels. The zero-floor weak optimum is the infimum of strict feasible norms because an earlier strict witness exists. No rank assumption enters this experiment. The bounds concern shared raw ranking and keep any predictive or delivery experiment separate.

The working-set solver uses a fixed numerical proposal buffer and adds the strongest missing violation per endpoint. The full original comparison operator evaluates proposal quality. The independent verifier outward-encloses a nonnegative dual and checks every raw endpoint's exact minimum. It distinguishes an upper bound from a directly verified quantized candidate, a rational mixture with the independently authenticated historical anchor, and an inherited upper. The near-minimum criterion is a verified upper at most 1.05 times the verified positive lower. A larger bracket reports unresolved room in the fixed norm interval. [Frozen protocol](PROSPECTIVE_E608.md)

## Source and generated replay

Use Python 3.11, NumPy, SciPy and threadpoolctl. The listed paths refer only to the exact prior source stages. No actual features, rows, weights, labels or scores are used for this replay.

```sh
shasum -a 256 -c E608_STAGE.sha256
python3.11 -B fixture_e608.py \
  --e604-source "$E604_SOURCE" --e599-source "$E599_SOURCE" --e583-source "$E583_SOURCE" \
  --e501-source "$E501_SOURCE" --e506-source "$E506_SOURCE" --e510-source "$E510_SOURCE" \
  | cmp - GENERATED.safe.json
```

Two exact analytic optima test both floor brackets. Independent Fraction scoring checks all pair inequalities and the exact Frobenius norm of six rational mixtures. The fixture exercises working-set expansion, the matrix/adjoint identity, an identical-key tie, a clock stop, a fallback to the original certified upper, and refusal of altered historical matrix or receipt hashes.

## Authorized owner-local replay

Reuse the original E583 private configuration and E583 capacity receipt. Authenticate the completed E604 aggregate at SHA-256 `5b7196f681b8fabfa05b5c4bfde5b584747276178bcb117e22c34275a696a8db`. All supplied paths are canonical absolute paths. The output directory is fresh under an owner-only parent. Use the registered 900-second external wall and 4 GiB RSS monitors, and two BLAS threads. The CLI prints only the aggregate SHA-256.

```sh
E608_SHA=$(shasum -a 256 E608_STAGE.sha256 | cut -d' ' -f1)
python3.11 -B owner_e608.py --stage-sha256 "$E608_SHA" \
  --e604-source "$E604_SOURCE" --e604-aggregate "$E604_COMPLETE_AGGREGATE" \
  --e599-source "$E599_SOURCE" --e583-source "$E583_SOURCE" \
  --e583-config "$E583_PRIVATE_CONFIG" --e583-aggregate "$E583_COMPLETE_AGGREGATE" \
  --output "$E608_FRESH_PRIVATE_OUTPUT"
```

`verified-brackets.safe.json` retains exact squared-norm endpoints, outward-rounded display decimals and the direct, mixed, or inherited certificate provenance. Only aggregate comparison/endpoint counts, exact proof arithmetic summaries and sealed parent commitments leave the process.
