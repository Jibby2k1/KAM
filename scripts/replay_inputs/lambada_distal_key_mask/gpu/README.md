# E171 matched distal key-access trial

This isolated stage uses the already selected 384-passage CIMeC
author-development panel with no normalized exact passage overlap against
the full E164 benchmark. It keeps every original token, physical position,
late context key and previous gold subtoken in all three conditions.
The two masked arms disagree only on which one- or two-token old position
span is excluded as a key at every layer. The test measures access to the
exact earlier mention relative to a geometry-matched non-target sham.
Shams can carry relevant information. This comparison is separately locked
from the earlier source test for same-shape lexical replacement.

Use one Joel RTX PRO 6000 with the existing E164 registered Llama directory
and seven model assignments. Validate the supplied source package
`SOURCES.sha256` before staging. The Slurm runner accepts only blinded token
input. Do not copy the private role map into the GPU stage.

```sh
cd "$E171_STAGE"
sha256sum -c SOURCES.sha256
sbatch e171_lambada_distal_masks.sbatch "$E171_STAGE" \
  "$E164_REGISTERED_LLAMA" "$E171_PRIVATE_BLINDED_WIRE"
```

The runner blocks on exact generated all-layer causality, key geometry,
finite numerical and paired timing admission before any held file read.
One timed call includes building the causal carrier/mask, model prefill,
target-vocabulary projection and output reduction. Historical E164
directional performance on its different dataset is neither imported
nor used for choosing any mode.

Grade only after all seven model scores and all three branches are sealed.
The role map contains one blinded target-arm designation per original
passage and an exact-normalized component ID. Keep it and all row-level
outputs outside exported artifacts. The output contains aggregate
accuracy, paired exact NLL, untouched and KAM-minus-dot contrasts, with
prespecified thresholds and scope in [Protocol](PROTOCOL.md).

```sh
python -B grade.py --run "$E171_SEALED_RUN" --seal "$E171_SCORE_SHA256" \
  --roles "$E171_PRIVATE_ROLE_MAP" --output "$E171_AGGREGATE_OUTPUT"
```

The generated fixture uses actual tiny Llama SDPA and the original KAM and
dot residual modules with nonzero parameters. It tests bitwise masked-key
and future-token/pad isolation, explicit finite-state and full-response
positive controls, target likelihood denominators and B8 projection.
A separate pure-Python audit can check the entire held blind wire and exact
key geometry with byte commitments in a private workspace. It consumes
neither the role map nor any model outcomes.
