# Balanced printed-key supervision

Balancing the answer under valid key changes restored supplied-key response on this generated benchmark. On the preregistered held-out eight-filler reversed-role condition, the balanced head recovered both addresses, both voices, both complementary role questions and both mirrored choice layouts for **48/48 units in all five seeds**. The canonical-address control recovered **0/48**, a paired difference of **+100 percentage points** with a finite-panel bootstrap interval of `[100, 100]`. The primary gate passed. Identical coarse operator inputs recur across the generated units, which limits the interpretation of that degenerate interval.

| Raw full view | Held-out short reversed filler | Held-out eight-filler reversed roles | 16 and 32 reversed fillers with all voice mixtures |
| --- | ---: | ---: | ---: |
| Original archived both-SiLU | 100% | 0% | 0% |
| New canonical-address supervision | 100% | 0% | 0% |
| New balanced-address supervision | 100% | 100% | 100% |
| Exact printed-key mask on any of those same heads | 100% | 100% | 100% |

Both newly fit arms see identical 384 training context texts, 3,072 distinct presentations, matching 384 parameters, initialization, optimizer settings, and exactly 32,768 scheduled training exposures per seed. The canonical control asks about two separately keyed records with the same role direction. The balanced arm asks about the identical first record and a separately keyed reversed-role record in the same context. Thus only half of the printed keys and the corresponding gold answer change, with voice, layout, role, and gold-slot marginals preserved. The held-out vocabulary, verb forms, frames and seeded contexts are new. Transfer predictions were sealed before joining their answer file. Ten new CPU fits used 9.81 measured seconds for fit and development checks, excluding inference and setup.

The balanced full head completed all 12 valid stress panels, including first/last placement and unseen longer counts. All five balanced seeds reached 100% development completion by step 32. The canonical control plateaued at 75% across the four development panels. Initial gradient cosines and branch norms are in the aggregate. Atomic signed own-role margins moved from **−25.745 to −5.632** on nonmatches in the new canonical arm to **−1.877 to +0.554** in the balanced arm. Balanced matched margins were **+87.287 to +111.492**. This supports stronger use of the provided key-equality feature and reduced scoring leakage from other records in this scaffold.

Both arms' raw scores still answered every malformed held-out query. Under balanced supervision, all triple-duplicate rows remained above `log(9)` in absolute logit, a nominal threshold without calibration. The structural guard abstained on all 3,840 malformed queries and retained all 9,216 valid rows. The exact product over the prescribed lexical cues did the same. This is a controlled intervention on using an explicitly supplied key. It provides no measurement of evidence retrieval, open language modeling, or natural semantic transfer.

## Replay

Use Python 3.11 with PyTorch 2.10.0 and NumPy 2.4.6. `GRAMMAR`, `PILOT`, `STRESS`, and `ORIGINAL_FIT` refer to the pinned upstream generator, fitted-pilot source, frozen-stress source, and original selected checkpoint directory. Upstream pins are in `protocol.json`. Local refits have changing wall times, so use their receipt hashes when replaying the three scoring phases.

```sh
python -B evaluate.py --self-test
python -B data.py build --grammar "$GRAMMAR" --source local-source
python -B data.py qualify --grammar "$GRAMMAR" --source local-source --out local-qualification.json
cmp qualification.json local-qualification.json
python -B train.py fit --source local-source --qualification local-qualification.json \
  --qualification-sha256 "$QUAL_SHA" --preregistration preregistration.json \
  --pilot "$PILOT" --stress "$STRESS" --out local-fit
python -B train.py predict --source local-source --qualification local-qualification.json \
  --qualification-sha256 "$QUAL_SHA" --preregistration preregistration.json \
  --pilot "$PILOT" --stress "$STRESS" --fit local-fit --fit-sha256 "$FIT_SHA" \
  --original-fit "$ORIGINAL_FIT" --out local-blind
python -B evaluate.py --source local-source --qualification local-qualification.json \
  --qualification-sha256 "$QUAL_SHA" --preregistration preregistration.json \
  --fit local-fit --fit-sha256 "$FIT_SHA" --blind local-blind --blind-sha256 "$BLIND_SHA" \
  --out local-aggregate.json
```

The original aggregate SHA-256 is `c23fab5733580d7638bfde4e260b8b2da61f89656a8703beabbade5336955e08`. No raw checkpoints, source rows, or score vectors are part of this release package.
