# Reproduce the Texas causal discovery comparison

The native stage uses one approved non-Bala RTX PRO 6000 Blackwell GPU and the same frozen Llama/BF16/Flash runtime as the registered base stock run. The independent owner grade uses an ordinary `hpg-default` CPU job. Both run from the protected stage with verified `SOURCE.sha256`, exact prospective `PROSPECT.md`, and a separately pinned `residual_discovery.sbatch`. Authenticate the fixed role issuance and blind wire when copying only those two files within owner custody to `discovery-worker/` under the native stage. Leave owner orientation in the original source stage. Neither job needs confirmation material.

## Native worker

Reserve one GPU on `hpg-rtx6000` under a non-Bala account. The previous Texas benchmark used Joel Harley's account and QoS. Start with two CPU cores, 32 GiB of memory and 30 minutes. The native forward limit is 17,296 including the two support counties. Each batch invocation runs the generated exact-word tests first.

```sh
sbatch [one non-Bala RTX PRO 6000] residual_discovery.sbatch score STAGE_SHA PROSPECT_SHA WRAPPER_SHA
```

The source issuer produced both fixed role authorizations in `kam_census_texas_causal_source_v1.GsJiC8PY/results/texas-causal-source-54259736`. Give the new native stage only the safe issuance and discovery wire in owner-only directories. The wrapper authenticates immutable model and reusable dependency code. The worker never requests the private orientation or confirmation handle file.

For each native job the protected record directory is `results/residual-native-SCORE_JOB/`. Match the independently hashed `residual-worker.safe.json` to job completion, scheduler allocation and the printed digest. The safe worker receipt contains audit settings and a tape commitment. The separately hashed `residual-discovery.private.json` contains native score words, represented edit audits and opaque IDs. It contains no hidden state vectors.

## Owner grader

Once the GPU job completes and its safe receipt agrees with its printed digest, submit the independent CPU grade with the exact job ID and receipt digest.

```sh
sbatch [one UF-Dsi CPU] residual_discovery.sbatch grade STAGE_SHA PROSPECT_SHA WRAPPER_SHA SCORE_JOB SCORE_RECEIPT_SHA
```

The grade checks worker provenance, entire opaque score roster, fixed support canaries, finite BF16 scores, all issued sites and represented dose gates before opening the exact discovery orientation. Then it rebuilds each typed label from the frozen source record and assignment. It verifies every decoded rendered prompt against the corresponding publisher payloads, menu, query and bank spans. Export only `results/residual-grade-GRADE_JOB.safe.json`. Confirmation stays sealed if discovery nominates layer 16.

The registered bootstrap resamples whole counties within printed row and retains all source menus and both donor directions. The two primary simultaneous metrics use logits. The practical literal decision uses exact row-weighted ratios formed from integer success and trial counts. The aggregate also carries the raw switch denominators. Both execution fixtures use only invented data.
