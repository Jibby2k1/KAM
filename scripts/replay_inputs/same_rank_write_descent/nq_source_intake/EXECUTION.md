# Fixed 45-member source intake

This owner-only CPU runner implements the registered [source intake](https://github.com/Jibby2k1/KAM/blob/43e51494/scripts/replay_inputs/same_rank_write_descent/nq_source_intake/PROSPECT.md) with SHA-256 `f6b3ee9859d8fafa1c7473300caa60638cde7425fd68a4d1bc804eff7646b974`. The runner never opens score files, executes a model, exports labels or changes existing custody. It requires two independently supplied exact digests from the successful 27-member reservation job. Verify the Slurm allocations for that job and the previous 18-object acquisition through accounting before launch. Authenticated saved artifacts suffice after those jobs leave the live queue.

## Required inputs

All paths in the table are relative to `/blue/uf-dsi/$USER`, apart from the tokenizer.

| Input | Path | Expected authority |
|---|---|---|
| Original publisher authority | `kam_nq_publisher_train_hf_v1/hf/hf-default-train.authority.v2.json` | `e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739` |
| Original 24 local objects and named manifests | `kam_nq_publisher_train_hf_v1/{shards,manifests}` | Existing original archive stage manifest |
| Three more acquired objects | `kam_nq_source_capacity_prefix27_data_v1` | Exact registered ranks 25–27 |
| New 18 acquired objects | `kam_nq_write_learning_source_members_v1` | Acquisition job 54254360. Exact registered ranks 28–45, independently rehashed |
| Old capacity | `kam_nq_publisher_train_hf_census_v2/census-54146544/source-capacity.safe.json` | `46807215fad368efa05cb27ad4eb0ecfa25202a46ad53ab0dc5549619f56ad8f` |
| Original role pointers and separate key | `kam_nq_source_span_confirm_source_v1/{sealed-54151946,membership-key.bin}` | `812816c563c8aa5073065ab31638759f6741886254c166584dc1f17f045e3261` for seal |
| Exact 27-member capacity | `kam_nq_source_capacity_prefix27_results_v1/prefix27-capacity-54232371.safe.json` | `4fd99dab15ece1db7e4c44987913b63bf07d9cbb6a9f08e0f1c2a6ebf15cd47c` |
| Exact independent 27-member reservation | `kam_nq_source_roster_prefix27_results_v1/roster-54250303` | Independent receipt and membership digests from completed owner job |
| Exact independent 27-member key | `kam_nq_source_roster_prefix27_results_v1/authority/roster-key.bin` | Domain-scoped digest inside the exact reservation |
| Named supplemental reservations | `kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json` | `15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b` |
| Archived tokenizer | `/blue/bala1s/$USER/kam_llama3_factorial_v1` | Old tokenizer and config exact bytes. Model weights are untouched |

Use a fresh protected code stage and result parent. Verify the published intake prospect, complete source manifest, earlier CPU package manifests, and previous reservation job and digests before proceeding. Retain original source objects in their three separate directories. Use the archived source environment (`pytorch/2.8.0` plus the existing KAM venv, with libraries available offline). A 90-minute non-Bala CPU request allows for two passes over just the added files and one identity pass over all files. Limit thread counts as in the earlier prefix27 CPU replay. No GPU is requested.

On `PYTHONPATH`, put the new source directory first, followed by the original role issuer, prefix27 census, prior census correction, original publisher acquisition plus `hf/`, and the archived source geometry helper directories (including `legacy/`). The new directory also supplies the exact original `acquire_members.py` from the intake package. Prepare a new independent 32-byte owner-only key in a protected directory. Its commitment is SHA-256 over ASCII `kam:nq:write-learning-intake:v1:membership-key:` immediately followed by those 32 bytes. Store the commitment independently before executing.

```sh
python -BWerror fixture_prefix45_intake.py
python -BWerror prefix45_intake.py \
  --protocol "$PROSPECT" --authority "$REGISTRY" \
  --old-shards "$SHARDS_24" --extension27-shards "$APPEND_3" --extension45-shards "$APPEND_18" \
  --nq-manifests "$ORIGINAL_KNOWN_MANIFESTS" --extra-ledger "$ORIGINAL_LEDGER" \
  --old-capacity "$CAPACITY24" --old-seal-dir "$SEAL24" --old-key "$KEY24" \
  --capacity27 "$CAPACITY27" --reservation27-dir "$SEAL27" \
  --reservation27-sha256 "$SEAL27_SAFE_SHA" --membership27-sha256 "$SEAL27_POINTER_SHA" --key27 "$KEY27" \
  --intake-key "$NEW_KEY" --intake-key-sha256 "$NEW_KEY_SHA" \
  --tokenizer-root "$LLAMA_TOKENIZER" --out "$FRESH_OWNER_RESULT" --seal-roles
```

Dropping `--seal-roles` produces the capacity report only. With the flag, the same one-per-component registry priority fixes all three separate roles. Each band's first eight pointers are basis-only, the next sixteen optimizer-only and the next eight development-only. The owner bundle contains a safe aggregate and, on a pass, three separate mode-0600 pointer files named `basis.private.json`, `optimizer.private.json`, and `development.private.json`. The latter contain only the scoped pseudonyms, publisher member, one-based ordinal, width band and geometry commitment. No role can be materialized using the intake itself.

## Replay and interpretation

All 45 compressed bytesets are authenticated in their existing custody before opening a publisher footer. The first pass projects identity for every publisher row before inspecting geometry. It rebuilds the original 24-member identity graph and the 27-member expansion, checks exact pre-geometry counters and prior bridges, and independently resolves each protected role pointer. Every reservation is expanded by the complete matching component, so a new row connected only through an excluded or annotation-ineligible row still inherits the exclusion. The new worker independently verifies the earlier selection's pointer HMACs and protected ordering. It relies on the independently authenticated prior CPU exact capacity and roster replays for previously measured geometry rather than rendering any prior row.

Only unreserved rows in ranks 28–45 are subsequently rendered. In a component with more than one eligible appended row, the original row priority chooses a single representative before dividing into bands. The public component priority domain from the new prospect controls the role slices. The new pseudonym key does not alter ranking. Geometry is used transiently for eligibility and is never output in decoded form.

The aggregate distinguishes a collapse involving any two earlier reserved components, one involving two sealed prefix27 confirmation components, and a bridge from that confirmation into an original role. These are graph observations. The worker does not change the existing independent 48-plus-48 roster, categories, or denominator. A source pass concerns the scoped project overlap checks and the registered publisher objects. Unknown pretraining exposure and history gaps are retained from the old receipt.
