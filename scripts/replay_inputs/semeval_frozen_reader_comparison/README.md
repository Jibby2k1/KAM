# Frozen role readers on SemEval-2010 Task 8

The two frozen readers saw the same 48 source-qualified opposite-direction pairs from four SemEval relation families. The relation and candidate spans were supplied. The primary measure requires the mean aligned A/B score to choose the correct role direction in both source sentences, using four role and option layouts per sentence. This measures role direction with a supplied relation. It is separate from the original SemEval relation-classification task. The panel came from the original training release and excluded the older reused examples. The official SemEval test was unopened.

| Frozen reader | Intact | Marked spans masked | Mentions only | Intact minus mentions only, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Llama 3 8B Instruct, NVIDIA HPG | 28/48 | 22/48 | 21/48 | +14.6 pp [2.1, 29.2] |
| SmolLM3-3B, Apple Metal | 16/48 | 11/48 | 10/48 | +12.5 pp [0.0, 25.0] |

Llama passed the preregistered context-use gate. SmolLM3 missed the minimum intact accuracy and strictly positive interval criteria. The mask-retention gate failed for both readers. The within-reader mask effects were −12.5 pp [−22.9, −2.1] for Llama and −10.4 pp [−20.8, −2.1] for SmolLM3. Masking replaces the marked spans while preserving all other text. Five of 96 sentences contain an exact marked phrase outside those spans. The paired intervals are conditional on the four fixed families and support within-reader comparisons. The two readers have different model and device configurations, and their results are descriptive across models.

The HPG job completed in 1 minute 2 seconds under the Joel account with one RTX PRO 6000. The scheduler time and score-seal elapsed times cover different operations and support no cross-device speed comparison. The two device locks are byte-identical and refer to the same blind prompt and gold digests. Each model score seal records scoring completion while the grade labels remained unread by the scorer. The public release includes source, execution commitments, scheduling and aggregate counts. Prompt text, row directions and raw model scores are kept separate.

## Replay

Regenerate the admitted inputs from the [SemEval reader materialization](../semeval_native_role_reader/README.md). The count-only reader receipt, separate private reader and grade arrays, registered checkpoint snapshot, and device loaders are inputs to the frozen model comparison. Use separate working directories for the two devices. The exact loader sources in this repository are [Llama CUDA](../fewrel_llama_context_hpg/score.py) and [SmolLM3 Metal](../fewrel_smollm3_role_replication/replicate.py).

```sh
python -B verify_public.py
python -B semeval_score.py fixture
python -B freeze_trial.py --reader "$PRIVATE_READER" --gold "$PRIVATE_GOLD" \
  --admission "$SOURCE_ADMISSION" --mlx-loader "$MLX_LOADER" \
  --cuda-loader "$CUDA_LOADER" --output "$WORK"
python -B semeval_score.py score --work "$WORK" --model "$MODEL" \
  --loader "$DEVICE_LOADER" --backend "$BACKEND"
python -B semeval_score.py grade --work "$WORK"
```

`BACKEND` is `cuda` or `mlx`. `semeval-role.sbatch` is the archived HPG invocation. The verifier needs the published sibling protocol artifacts and does not open raw source or score files. Per-family raw strict accuracy, binary NLL, and token length aggregates are included in the device receipts.
