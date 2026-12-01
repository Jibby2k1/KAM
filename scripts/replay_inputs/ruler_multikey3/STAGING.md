# Legacy NVIDIA RULER MultiKey-3 qualification and sealed runner

The pinned standalone NVIDIA task rendered 128 test rows at each nominal budget and 16 disjoint timing rows. Each prompt contains one requested UUID pair among distractors of the same format. No essays or third-party filler are used. Independent parsing verified every query and found 53,266 unique keys and payloads across all 272 cases. The wrapper and prefix were byte-identical to those rendered with the archived Llama tokenizer. A separate process reproduced all nine private output files exactly under a different hash seed. [Source protocol](PROTOCOL.md) · [NVIDIA source and Apache-2.0 license](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a)

The nominal 4K and 8K sizes include the original 128-token generation budget. Actual test input ranges are 2,449–3,966 and 6,526–8,064 tokens, respectively. The shorter cases reflect NVIDIA's stock 25-needle decrement when the first sample would overflow. Each model receives identical prompts within a width. The 4K and 8K samples are independently drawn. The exact metrics apply to this one synthetic task.

## Compute staging

The immutable `e154-stage` directory contains the score runner, scheduler file, source hashes, frozen panel receipt, and public code and checkpoint identity commitments. Copy it into the specified private HiPerGator stage. Add just the four prompt files from `panel-v1/blind` into its `blind` subdirectory. The chooser has no answer-file interface. Verify the source-only checksum list, then use the registered launcher if the source and timing gate are authorized.

```sh
cd /blue/bala1s/rvalle1/kam_ruler_multikey_dec01_v1
sha256sum -c SOURCES.sha256
sbatch ruler_multikey.sbatch
```

The launcher uses one Joel RTX PRO 6000, the registered offline Llama 3 8B model, Torch BF16 with SDPA, and all seven untouched or matched assignments. It reuses the exact legacy checkpoint loader, Boolean mask, causal-cache step and inherited cache parity canary. The task-specific code directly encodes the official full text plus assistant prefix, adding no second wrapper or BOS. It limits each input plus continuation to its exact declared budget and the native 8,192-token context. Greedy continuations use natural EOS IDs as loaded by the frozen model configuration. The runtime verifies the tokenizer's end-of-turn and end-of-text IDs and requires the effective stop rule to agree across assignments and stages. It records that rule. The inherited generic 4,096-token scoring function is unused.

Each checkpoint warms one natural prompt per width and times a separate eight-row roster per width with natural EOS. One generated 8,064-token input forces 128 decode steps for capacity diagnostics. Forced tests and warmups contribute to preflight wall and memory, while only the two natural timing strata are extrapolated to 128 rows each. The receipt includes actual preflight wall plus 20% headroom on projected held time and second model loads, and 120 seconds for closure. Advance only at or below 50 minutes projected and 80 GiB worst measured allocated/reserved memory. The application stops at 58 minutes and the reservation has a one-hour wall. A measured admission miss ends normally without reading held prompts. The runner seals all seven test outputs before the separate scorer can join labels. The timing projection is empirical and can miss changes in decode length between the independent panels.

## Separate grade and CPU fixture

The local grader requires complete private continuations and the externally recorded score-seal digest. Keep answer files under the original protected `panel-v1/truth` directory. The reporting code reads each exact gold file only after verifying every generation commitment, input width and allocation threshold. It uses the pinned NVIDIA `postprocess_pred` and `string_match_all` functions. The companion strict metric requires the entire postprocessed continuation, including case, to equal the reference UUID. Per-width effects use unrounded paired row hits from the three matched seeds and the common untouched checkpoint. The released aggregate contains no generated continuations, IDs or reference answers.

```sh
python -B local_fixture.py
python -B grade_local.py --run "$PRIVATE_RUN" --truth "$LOCAL_TRUTH" \
  --upstream official-main --expected-score-seal "$SEALED_SHA" --out "$NEW_AGGREGATE"
```

The CPU fixture checks an exact 8,192-token boundary, fresh cache state, Boolean masks, EOS versus forced decoding, application-gate arithmetic and incomplete-score rejection. It also checks both scoring rules and the paired analysis on generated examples. No CUDA checkpoint or model score was used for source or runner qualification.
