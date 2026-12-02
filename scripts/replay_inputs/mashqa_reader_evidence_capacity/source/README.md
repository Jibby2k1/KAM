# Replay E485 MASH-QA answer source qualification

This owner-local source replay counts whether the E480 quote-reading controls can be delivered on exact source spans. Run assessment and tuning independently. The fixture uses generated source only. The owner command authenticates the exact publisher ZIP in place and accesses only its literal original `_train` member. It replays the historical role and source commitments. The stage has no loader for a model, candidate ranking, prediction, remote transport or original `_val`/`_test` member.

The assessment selection is a source-filtered subset of E466 unused training. It provides an answer-string endpoint on an existing retrieval cohort, with no author paper test or independent novelty claim. The tuning invocation draws exclusively from the originally enrolled tuning components. It can use additional authored questions within those components after freezing one original canonical pair per component. No original tuning-side answer file is opened. The script reconstructs exact source support footprints directly from the original train release.

The independently checked worst-five bound includes both separators and chat framing. Relative donor bins and donor uniqueness use physical sentence coordinates. Matched evidence changes may also change answer relevance. No passage relevance annotation, semantic sufficiency, model competence or inference cost is inferred by this gate.

## Generated replay

Use Python 3.11 or newer. The generated fixture uses the byte-accurate generated tokenizer and source only. If the exact published Llama tokenizer file is already in owner custody, an optional tokenizer-backed generated-only test is available with the same Python binding and checks the exact four special token IDs, literal multi-byte whitespace rendering, and worst-case append geometry, retaining the model and corpus closed.

```sh
shasum -a 256 -c E485_STAGE.sha256
python3 -B fixture_e485.py | cmp - GENERATED.safe.json
python3 -B fixture_e485.py --tokenizer "$PINNED_LLAMA_TOKENIZER"
```

## Owner-local counts

Set `KAM_SCRATCH` to the exact canonical parent scratch tree and use the same existing inputs as E466. Use the exact tokenizer JSON registered in E144/E334, SHA-256 `c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78`, and an installed `tokenizers` binding. Use fresh canonical output directories. Substitute the exact E485 stage manifest SHA and real owner paths. The only printed value on success is the safe receipt digest. A scientifically failed gate still writes the complete safe census with `source_gate_passed:false`, and emits no private roster.

```sh
owner_count() {
    python3 -B project_e485.py --stage-sha256 "$E485_STAGE_SHA" \
      --parents "$KAM_SCRATCH" --archive "$EXACT_AUTHOR_ZIP" \
      --e448-graph "$KAM_SCRATCH/mashqa_file_roles_e448_v2/owner-audit-v2/source-before-annotation.safe.json" \
      --e448-capacity "$KAM_SCRATCH/mashqa_file_roles_e448_v2/owner-audit-v2/capacity.safe.json" \
      --e450-handoff "$OWNER_E450_HANDOFF" --e450-nonce "$OWNER_E450_NONCE" \
      --e461-receipt "$OWNER_E461/projection.safe.json" \
      --e461-membership "$OWNER_E461/owner-private/pure-train-members.private.jsonl" \
      --e461-schedule "$OWNER_E461/owner-private/assessment-twins.private.jsonl" \
      --tokenizer "$PINNED_LLAMA_TOKENIZER" "$@"
}
owner_count --role assessment --e466-materialization "$OWNER_E466/materialization.safe.json" \
  --output "$FRESH_E485_ASSESSMENT" --include-private-plan
owner_count --role tuning --output "$FRESH_E485_TUNING" --include-private-plan
```

When needed by a later owner materializer, `--include-private-plan` writes `owner-private/replay-plan.private.json` only on a pass. It gives a whole-component ordered roster and, per endpoint, the oracle/sham ordinal sets, gold-to-sham coordinate mapping, shared filler, rendered widths, and original E466 row ordinal (assessment only). It contains no raw text and remains private. The later numeric prompt wire must use independently shuffled opaque request ordinals and must keep this plan, all role and grouping information, all QA keys and the source locally.
