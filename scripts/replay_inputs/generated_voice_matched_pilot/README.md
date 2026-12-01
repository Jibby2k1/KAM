# Matched Q/K pilot on generated voice and role binding

The preregistered full-view result passed. The both-SiLU head completed both voices, both complementary questions, and both candidate layouts on all 48 longest conflicting-noise base units for all five matched seeds. The affine head completed zero. The difference is **+100 percentage points** with a paired bootstrap interval of `[100, 100]` points at both the base-unit and verb-cluster levels. The degenerate interval reflects uniform outcomes on the finite generated sample, which exposes the same coarse operator inputs across many lexical variations.

| Q / K activation | Full neutral short / long | Full conflicting short / long | Marked record, all four conditions |
| --- | ---: | ---: | ---: |
| Identity / identity | 0% / 0% | 0% / 0% | 0% |
| Identity / SiLU | 100% / 100% | 0% / 0% | 100% |
| SiLU / identity | 0% / 0% | 0% / 0% | 0% |
| SiLU / SiLU | 100% / 100% | 100% / 100% | 100% |
| Deterministic order | 0% / 0% | 0% / 0% | 0% |

The table reports strict both-voice completion. The order control answered 50% of presentations correctly and never completed a both-voice tile. The aggregate preserves per-voice strict recovery, row accuracy and coverage, seedwise results, four separate length/noise cells, macro values, and matched contrasts.

The same event-key equality flag was supplied to each trainable head. Full-view scoring pooled all candidate-bearing records. The marked view kept the unique record with the printed query key. This is a supplied-pointer feature integration test, and the input representation deliberately shares the `was` and `by` flags between both displayed candidates. An affine key projection cancels these voice flags in the candidate difference, leaving only signed order. That makes opposite native order across the two voices incompatible with a fixed correct strict answer on the marked record. A nonlinear key can instead use a voice-conditioned order. In the full view, the affine query's role-dependent slope is the same for the target and the distractors. Summing logits over both target voices, balanced opposite-role filler records take the opposite role slope required in the neutral case. That explains the conflict under this scaffold and these particular input coordinates. It makes no claim about the feature representations or retrieval behavior of a pretrained natural-language model.

All 40 fits used 384 parameters, identical initial bytes and minibatch row order within seed, 512 optimizer steps and 32,768 row exposures per fit. Development metrics selected checkpoints before transfer features were computed. The separate transfer scores were sealed before loading the transfer truth. The 48 transfer units crossed both voices, roles, layouts, lengths and noise levels, with the source scenario held fixed within a tile. The original generated benchmark keeps names, forms and template frames disjoint across splits. Those surface distinctions were not learned as a vocabulary because the feature map keeps lexical identity out of the head. Measured one-thread PyTorch CPU time was 5.91 seconds for fitting and development checks across the full grid, excluding setup and transfer.

## Replay

Use Python 3.11, PyTorch 2.10.0, NumPy 2.4.6, and the generated voice fixture under `VOICE_FIXTURE`. The package includes the public trace commitments and aggregate. Fresh fitting has different wall times. Use the replayed fit receipt hash for blind prediction and compare the checkpoint and prediction content hashes to the frozen receipts.

```sh
python -B pilot.py fixture
python -B evaluate.py --self-test
python -B pilot.py fit --source "$VOICE_FIXTURE" --stage local-fit \
  --preregistration preregistration.json
python -B pilot.py predict --source "$VOICE_FIXTURE" --stage local-blind \
  --preregistration preregistration.json --fit local-fit --fit-sha256 "$FIT_SHA256"
python -B evaluate.py --source "$VOICE_FIXTURE" --stage local-blind --fit local-fit \
  --preregistration preregistration.json --fit-sha256 "$FIT_SHA256" \
  --blind-sha256 "$BLIND_SHA256" --out local-aggregate.json
```

The frozen aggregate SHA-256 is `d9d0c34bfc1db66850876fe2503ee106ac35b8da1819b31475f05ec5db7ce4c9`. No checkpoints, raw score vectors, training text or row-level truth belong in this package.
