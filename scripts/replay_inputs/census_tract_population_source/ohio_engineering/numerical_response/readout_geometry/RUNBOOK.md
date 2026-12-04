# Reproduce the crossed Ohio readout diagnostic

This scratch package repeats the previous 864 Ohio engineering views. The exact published geometry prospect must be placed beside the five Python files as `PROSPECT.md`. Keep Texas and all other roles outside the new source and result stages. Build an immutable `SOURCE.sha256` from the five Python file hashes and the exact prospect hash. Verify the manifest from an independent recorded digest before running.

The blind process needs only the sealed Ohio worker wire, source issuance, original aggregate, exact source and native helpers, and the approved model. The original owner orientation and historical private score tape must stay out of its stage. The owner grader runs separately with no model. Every old score word is authenticated before either owner orientation is read.

## Native worker

Use the original single RTX PRO 6000 Blackwell runtime, torch 2.8.0+cu128, BF16, Flash-only uncached batch one, and no TF32. The worker does 1,728 scheduled native forwards and four extreme-width repeats. It uses the original full-vocabulary final-token path without a second readout forward. Model loading and whole-shard authority checks are additional. A 30-minute job is a practical first reservation, with an inexpensive owner CPU run after completion. No elapsed time is measured yet.

```sh
python -BWerror readout_worker.py \
  --wire "$OHIO_ROLE/worker/wire.private.json" --wire-sha256 "$WIRE_SHA" \
  --issuance "$OHIO_ROLE/issuance.safe.json" --issuance-sha256 287a731bfd0b241bc30853684571a9b6fa630f230b416849516e65021ce10e53 \
  --old-protocol "$OLD_ROLE_STAGE/NUMERICAL_RESPONSE_PROSPECT.md" \
  --old-grade "$OLD_STOCK_RESULTS/response-grade-54253984.safe.json" \
  --old-grade-sha256 c6b2b83a923d8760068438b04429ea4841d9e74c0f07b11c2aced02143f77d3d \
  --protocol "$STAGE/PROSPECT.md" --protocol-sha256 "$PROSPECT_SHA" \
  --stage-manifest "$STAGE/SOURCE.sha256" --stage-sha256 "$STAGE_SHA" \
  --response-helper "$OLD_WORKER_STAGE/response_stock.py" --stock-helper "$STOCK_HELPER" \
  --native-helper "$NATIVE_HELPER" --model-root "$MODEL_ROOT" --output-dir "$WORKER_OUTPUT"
```

The independently pinned `readout-geometry-worker.safe.json` binds `readout-geometry.private.json`. It attests the original wire and issuance SHA, prospect and stage, immutable model and runtime, canary widths and compared words, Slurm job, vocabulary inventories, and absence of held/owner data access. The private rows carry four sets of three BF16-promoted score words, two unrestricted top IDs and FP64 vocabulary normalizers, and six score-blind pair geometry projections. The two BF16 last states and the extended prompt's common old state are consumed transiently. Geometry uses FP64 ideal row-contrast dot products with exact native-state lifts, then distinguishes those from represented logits. A common-position numerical difference is kept separate.

## Owner CPU grade

Authenticate the completed new job and original recorded job on the same required native partition and resource family before grading. In older HPG runs the original numerical source stage, production result directory and safe grade were under `kam_census_ohio_formats_role_v1`, `kam_census_ohio_formats_role_results_v1/formats-role-54250738` and `kam_census_ohio_formats_stock_results_v1`. The original native private execution is `response-stock-54252641` beneath that results directory. Use the exact replacement worker source stage from the old job receipt. Earlier Ohio reservations use the first owner's `ohio-role-54247733` and `ohio-stock-grade-54249253.safe.json`.

```sh
python -BWerror grade_readout.py \
  --role-dir "$OHIO_ROLE" --worker-dir "$WORKER_OUTPUT" \
  --worker-job "$COMPLETED_WORKER_JOB" --worker-receipt-sha256 "$WORKER_RECEIPT_SHA" \
  --old-worker-dir "$OLD_STOCK_RESULTS/response-stock-54252641" \
  --old-role-stage-manifest "$OLD_ROLE_STAGE/SOURCE.sha256" \
  --old-worker-stage-manifest "$OLD_WORKER_STAGE/SOURCE.sha256" \
  --old-protocol "$OLD_ROLE_STAGE/NUMERICAL_RESPONSE_PROSPECT.md" \
  --old-grade "$OLD_STOCK_RESULTS/response-grade-54253984.safe.json" \
  --prior-issuance "$PRIOR_ROLE/issuance.safe.json" --prior-grade "$PRIOR_STOCK_GRADE" \
  --prior-orientation "$PRIOR_ROLE/owner/orientation.private.json" \
  --protocol "$STAGE/PROSPECT.md" --protocol-sha256 "$PROSPECT_SHA" \
  --stage-manifest "$STAGE/SOURCE.sha256" --stage-sha256 "$STAGE_SHA" \
  --response-helper "$OLD_WORKER_STAGE/response_stock.py" --stock-helper "$STOCK_HELPER" \
  --native-helper "$NATIVE_HELPER" --out "$OWNER_AGGREGATE"
```

The existing packages must be discoverable on `PYTHONPATH` for the owner grade, including the original numerical worker and source role, the preceding Ohio source role and native stock grade helpers, and the source projection modules. The grader independently validates the exact imported original grading code. It compares 5,184 archived score words and 1,728 archived unrestricted top IDs against the matched newly observed cells. One binary mismatch halts the entire grade before any orientation. FP64 score aggregates use nats. Geometry margins use logits and hidden displacement uses native-state L2 units. Rates in paired effects are differences in proportions. County-level intervals are descriptive. This existing development role carries no new independent outcomes or causal intervention.

## Generated checks

With the original code as above, run:

```sh
python -BWerror fixture_readout_geometry.py "$STOCK_HELPER" "$NATIVE_HELPER"
```

The fixture uses an invented BF16 model through the actual native B1 helper, exact shared position and deliberate BF16 drift, both vocabularies, expected dot products, all 864 invented owner views, tied menus, one signed-zero mismatch, and a rejected archived mismatch before any owner file read.
