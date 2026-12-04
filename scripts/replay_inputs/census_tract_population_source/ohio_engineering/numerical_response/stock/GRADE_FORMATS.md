# Grade the frozen Ohio response-format comparison

The owner grader uses the prospective new 24-county role and the same 864 views in every admitted format. It recomputes all targets from the typed publisher counts and the fixed assignment and menu orders. It independently verifies that all 24 counties in the old enrollment are absent. No older predictions enter the calculation.

For the two letter arms, **exact response** means the correct unrestricted first option token. The bare token IDs are 32, 33 and 34. The forced-prefix token IDs represent space-prefixed A, B and C. A raw argmax tie follows the lowest token ID as in the native worker. **Strict menu** requires the correct choice logit to be uniquely largest. A tied menu is a strict miss even if its unrestricted first token is correct. **Choice-token conformity** asks whether the unrestricted first token is any registered option. The intersection of strict menu and exact first token is reported separately.

For direct decimal, **exact response** means the full canonical ASCII integer equals the displayed answer and generation ends with EOS or EOT within ten tokens including termination. The owner re-decodes the raw generated suffix with the pinned tokenizer. All invalid or nonterminating replies remain in the denominator. Also report any canonical integer, native termination, the stop and grammar distributions, and whether the number is the target, another menu count, the unchanged foil or another integer. Report following the factual payload only on views where that payload differs from the displayed answer.

Each format carries the complete-all-36 count, all six-order assignments, orbit and menu-order conjunctions, paired same-answer compensation, results by printed target position, and separate factual and controlled assignments. The two letter arms also report diagnostics by expected letter. Paired comparisons use exact-response rates for the 864 aligned views and the complete-family outcome. Prefill versus bare additionally reports strict menu and choice-token conformity separately. The paired intervals are descriptive, pointwise percentile intervals from 20,000 PCG64 seed 913927 resamples of whole counties within each of the four printed target positions. Every sampled county carries all 36 views in every compared arm. Exact decimal completion and correctness of one literal first token are explicitly different output criteria. Direct decimal retains the menu, and its instruction changes. This study does not identify a unique mechanism, set a causal gate, or authorize a new Texas role. If the prefill arm failed its geometry check before scoring, all 864 bare and direct views still support their paired comparison.

## Execute only after the independent worker completion is sealed

Use the same protected owner runtime as issuance and the untouched reader. Verify all staged source bytes under the separately known manifests. The CLI checks each manifest SHA, the pinned protocol, exact issuance, model and tokenizer identity, native precision, independent worker receipt SHA and job ID. It reconstructs the actual full-vocabulary canary comparison count from the exact two width-extreme rows and decimal generation lengths. Only after confirming the completed worker records does it open owner orientation. No checkpoint or model inference is needed for grading.

```sh
export PYTHONPATH="$OLD_OHIO_ROLE_CODE:$FORMAT_SOURCE:$ENVIRONMENT_PYTHONPATH"
python -BWerror fixture_reduce_numerical_formats.py
python -BWerror fixture_grade_numerical_formats.py --protocol "$FORMAT_PROSPECT"
python -B grade_numerical_formats.py \
  --role-dir "$SEALED_NEW_ROLE" --issuance-sha256 "$ISSUANCE_SHA" \
  --role-stage-manifest "$ROLE_STAGE_MANIFEST" --role-stage-sha256 "$ROLE_STAGE_SHA" \
  --stock-dir "$SEALED_WORKER_OUTPUT" --worker-receipt-sha256 "$WORKER_RECEIPT_SHA" \
  --worker-stage-manifest "$WORKER_STAGE_MANIFEST" --worker-stage-sha256 "$WORKER_STAGE_SHA" \
  --protocol "$FORMAT_PROSPECT" --protocol-sha256 b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b \
  --native-helper-sha256 5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4 --job "$COMPLETED_JOB_ID" \
  --old-issuance "$OLD_ISSUANCE" --old-grade "$OLD_SAFE_GRADE" --old-orientation "$OLD_OWNER_ORIENTATION" \
  --model-root "$PINNED_TOKENIZER_ROOT" --out "$FRESH_OWNER_AGGREGATE"
```

The independent receipt records aggregate counts, paired estimates, declared format scope and source digests. Individual county and view identifiers, population values, per-item labels, prompts, generated token sequences and scores stay in owner custody. The generated tests cover exact ties in the unsorted prefill token IDs, termination and malformed integer cases, the disjoint role, balanced paired samples, all-or-none prefill, and a discrepancy that stops before opening owner orientation. All implementation checks used generated rows.
