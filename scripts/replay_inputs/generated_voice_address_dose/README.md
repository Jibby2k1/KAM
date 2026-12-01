# How much paired key supervision does the generated reader need?

Pairing **6 of 48 training units** was enough to reach 100% strict completion in all five seeds on the four fresh length-4/8 filler panels. Pairing **12 of 48 units** was the smallest tested dose that also held up on all fresh length-16/32 filler and moved-position panels. Both arms had the same 32,768 row exposures as the other arms. Their respective edits changed the second requested key and answer on exactly **6.25%** and **12.5%** of scheduled training rows.

| Paired fit units | Changed row exposures | Reverse-role length 8 | Length 32, balanced / all active / all passive | First observed dev age at ≥90%, five seeds |
| --- | ---: | ---: | ---: | ---: |
| 0/48 | 0% | 0% | 0% / 0% / 0% | None through 512 |
| 6/48 | 6.25% | 100% | 80% / 80% / 40% | 64 |
| 12/48 | 12.5% | 100% | 100% / 100% / 100% | 64 |
| 24/48 | 25% | 100% | 100% / 100% / 100% | 32–64 |
| 48/48 | 50% | 100% | 100% / 100% / 100% | 32 |

Each strict tile requires both supplied keys, both voices, both requested roles, and both answer layouts. The table reports seed-mean fractions of the 48 held-out base units. The four shorter panels all attained 100% in every seed at 6/48 and above. At 6/48 the paired long-panel improvements over zero ranged **+0 to +100 percentage points** across seeds, with paired 95% intervals `[40, 100]` for balanced and all-active fillers and `[0, 80]` for all-passive fillers. At 12/48, all five seeds passed all 12 valid panels and each length-32 contrast improved by 100 points. Several valid shorter controls were already at 100% under zero dose. The intervals summarize this finite generated feature geometry. Repeated lexical trials can map to the same operator inputs, and these results do not estimate performance across new grammars, alternative nested fit-unit orders, or natural documents.

The experiment held the 384-parameter, both-SiLU head, 3,072 distinct scheduled row indices, ordered exposure, role/voice/layout balance, optimizer, and per-seed initialization fixed. The nested hash-selected dose is bundled with which generated fit units receive alternate labels. Five seeds and five doses took 11.98 seconds of measured fit plus development checks on one CPU thread. The saved checkpoints were chosen on 24 fresh development units. Independent generated source qualification precedes fit and checks the truth geometry. The model prediction stage then observes only held-out reader rows paired with frozen checkpoints. The evaluation stage joins truth after sealing the prediction bytes. The development ages are coarse grid observations, and the aggregate has per-seed ages, accuracy trajectories and early branch gradient norms.

All raw dose arms answered all 3,840 malformed-key rows. At every positive dose all triple-match rows still exceeded `log(9)` absolute logit, a nominal uncalibrated threshold. Every other malformed panel at a positive dose stayed below that threshold. The exact structural guard abstained on every malformed row and permitted every valid row. The exact key-masked head got every valid tile correct at all doses. These findings apply to the use of explicitly supplied key equality and surface voice cues in this directed scoring scaffold. They do not measure learned key discovery or evidence retrieval.

## Replay

Use Python 3.11 with PyTorch 2.10.0 and NumPy 2.4.6. `GRAMMAR`, `PILOT`, `STRESS`, and `BALANCED` point to the pinned generated voice corpus, matched voice head, frozen stress, and balanced-address source packages respectively. Replay from a writable copy of `BALANCED`. If its original generated inputs are absent, regenerate them into `BALANCED/private-source-v1` without running an earlier fit. `BALANCED/qualification.json` must have its published digest. The prior source lock and input dependency pins are recorded in `protocol.json` and in the prior balanced-address protocol.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B "$BALANCED/data.py" build --grammar "$GRAMMAR" --source "$BALANCED/private-source-v1"
python -B screen.py fixture
python -B screen.py prepare --balanced "$BALANCED" --grammar "$GRAMMAR" \
  --source local-source --qualification local-qualification.json --preregistration preregistration.json
cmp qualification.json local-qualification.json
python -B screen.py fit --balanced "$BALANCED" --pilot "$PILOT" --stress "$STRESS" \
  --source local-source --qualification local-qualification.json --qualification-sha256 "$QUAL_SHA" \
  --preregistration preregistration.json --out local-fit
python -B screen.py predict --balanced "$BALANCED" --pilot "$PILOT" --stress "$STRESS" \
  --source local-source --qualification local-qualification.json --qualification-sha256 "$QUAL_SHA" \
  --preregistration preregistration.json --fit local-fit --fit-sha256 "$FIT_SHA" --out local-blind
python -B screen.py evaluate --balanced "$BALANCED" --source local-source \
  --qualification local-qualification.json --qualification-sha256 "$QUAL_SHA" \
  --preregistration preregistration.json --fit local-fit --fit-sha256 "$FIT_SHA" \
  --blind local-blind --blind-sha256 "$BLIND_SHA" --out local-aggregate.json
python -B verify_release.py
```

Each phase prints the digest to use in the following stage. The original digest of `aggregate.json` is `9ba116fec814e8601d6e0569c9f356296ce7b722c647e0989749d3d1a63b6c47`. A second prediction and evaluation with the same frozen checkpoint bytes reproduced the original scores and aggregate byte for byte. Independently repeated CPU fits record new wall times in their receipts. This package contains scripts, locks, aggregate results and commitments to generated inputs and predictions. Raw rows, checkpoints, and prediction vectors stay separate.
