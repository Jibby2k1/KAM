# E170 isolated selector transfer stage

This source bundle reads six scaled live-token checkpoints previously locked
on PG-19 and the unchanged E164 closed LAMBADA token wire. It has no held
tokens, checkpoints, row outcomes or private group keys. The same source
will score exact whole-word and subtoken likelihoods for both selectors
under the original LAMBADA scoring function. The base reference uses the
original untouched E164 output after verifying its sealed source and shape.
The exact release scope and qualification criteria are in [Protocol](PROTOCOL.md).

## Staging

This command is for the authorized HPG operator after staging. The source
bundle itself has run only on CPU. Use the same registered Llama directory
and the same private held wire as E164 job 53731697. The on-cluster original
PG-19 scale artifact directory is
`$KAM_HPG_ROOT/kam_live_selector_scale_nov30_v1/pg19`. The original fit,
corrected validation and PG-19 test receipts and checkpoint files keep their
existing names and locations. No remote corpus copies or weight replacement
are needed.

```sh
cd "$E170_STAGE"
sha256sum -c SOURCES.sha256
sbatch e170_lambada_live_selector.sbatch "$E170_STAGE" "$REGISTERED_LLAMA" \
  "$KAM_HPG_ROOT/kam_live_selector_scale_nov30_v1/pg19" "$E164_HELD_WIRE"
```

The single Joel RTX allocation uses the exact E164 CUDA BF16 SDPA stack.
Generated fixtures check all six weights and width buckets with B8, replay
the original full causal readout, and test that both live hooks honor fixed
last32 eligibility. Every actual checkpoint must pass the frozen full
causality and projection checks. Optional last32 requires bitwise locality
probes on all six and the combined timing/memory gate. Held rows are first
read after the aggregate generated admission file is written. Keep
`terminal.json`, `score-seal.json` and `timing-admission.json` together.

Run grading in a private workspace with both score seals and the committed
E164 duplicate-component mapping. The E164 input for grading needs only its
original terminal, admission, score seal and untouched raw score file.

```sh
python -B grade.py --run "$E170_AUTHENTICATED_RUN" --seal "$E170_SCORE_SHA256" \
  --base "$E164_AUTHENTICATED_RUN" --groups "$E164_PRIVATE_GROUP_MAP" \
  --output "$E170_AGGREGATE_OUTPUT"
```

The Python fixture imports original git revision 214eb3d2 live adapter code
rather than another attention implementation, uses nonzero identical adapter
weights, and exercises causal mutation and both resource decisions without
held data. The history manifest checks archived fit code 8150b4d0… separately
from corrected PG-19 validation code 41e4387a…, then joins the six exact
serialized and parameter fingerprints. Only the primary full word accuracy
can pass the practical architecture criterion. Book or base-pretraining
exposure overlap remains unknown.
