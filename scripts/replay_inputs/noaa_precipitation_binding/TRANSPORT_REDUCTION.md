# Grade the frozen NOAA transport comparison

Authenticate the sealed raw worker scores, exact transport wire and original
owner release before grading. The original release SHA binds the typed source
files and grade key. Each source view must agree with a unique observation
in the worker evidence. The reducer uses both native answer orders across
112 views. In either vocabulary the worker's serialized margin is the
displayed second response minus its first response. The semantic order goes
from No–Yes to Yes–No. An exact tie fails.

Run the owner-only reducer after the raw worker tape has been sealed.

```sh
python3.11 -B fixture_transport_reduction.py
python3.11 -B reduce_transport_reader.py \
  --raw-scores "$SEALED_TRANSPORT_RAW" --raw-sha256 "$SEALED_TRANSPORT_SHA256" \
  --wire "$FROZEN_TRANSPORT_WIRE" --wire-sha256 "$FROZEN_TRANSPORT_WIRE_SHA256" \
  --release-dir "$OWNER_RELEASE_DIR" --release-sha256 "$OWNER_RELEASE_SHA256" \
  --grade-key-sha256 "$OWNER_GRADE_KEY_SHA256" --output "$FRESH_SAFE_RECEIPT"
```

For HPG, copy the reducer and its owner dependencies `materialize_development.py`,
`qualify.py`, `qualify_development.py` and `reduce_development_reader.py` into
the worker stage and bind them, this guide and `transport_reader_grade.sbatch`
in `GRADER.sha256`. Keep the two original worker JSON files, the locked release
manifest and the grade key in a separate owner-only release directory. After
the scoring job completes, record the raw score digest before submitting the
CPU reduction with `transport_reader_grade.sbatch` and the six arguments
`STAGE`, `OWNER_RELEASE_DIR`, `FROZEN_TRANSPORT_WIRE_SHA256`,
`SEALED_TRANSPORT_SHA256`, `OWNER_RELEASE_SHA256` and `OWNER_GRADE_KEY_SHA256`.

The safe result reports diagnostic and filler counts separately. Every cell
retains paired and pooled accuracy, both option orders, each of the four
opaque station/date scope slots, and observed response preference. Response
preferences distinguish the actual A/B or No/Yes token, the displayed
position, and the reconstructed No/Yes meaning in each order. Complete
context intervals are descriptive pointwise bootstraps for this fixed reader
on its reused development panel.

Only the diagnostic decimal-literal cell contributes to the registered
competence decision. It requires 12 target-only strict contexts, 10 full
strict contexts and at least 101 of 112 correctly scored full presentations.
The other factorial cells remain descriptive. Input or lineage drift stops
before writing an aggregate. A scientific failure writes a safe
`competence_stop` without a transcript, raw margin rows, source IDs or
answer labels. [Registered transport prospect](READER_TRANSPORT_PROSPECT.md)
