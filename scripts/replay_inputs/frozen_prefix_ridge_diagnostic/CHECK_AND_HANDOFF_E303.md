# E303 · Source-only generated diagnostic handoff

The archive expands under `stage-v1/`. It pins the frozen E290 stage, its passing generated L4 canary and its failed development seal. The final E290 checkpoint store stays in the existing owner account. Run E303's own wrapper against that read-only fit root. E303 has no command for either original held role and never passes the held seed to the generator.

## Local verification

The CPU fixture uses a separate synthetic panel for arithmetic tests and reconstructs the seven original visible-input commitments. Local ARM PyTorch 2.10 reproduced all input hashes. The original floating target hash checks remain on pinned x86 PyTorch 2.8.0+cu128. The registered assessment tape is constructed only after the registered calibration seal.

```sh
cd /path/to/stage-v1
shasum -a 256 -c E303_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B fixture_e303.py | diff -u generated-e303-fixture.json -
```

## Single registered L4

Use the exact independent digest for the outer manifest, the owner-only E290 fit root that directly contains the 20 `cell-XX/` directories, and a fresh new output path whose parent already exists. The supplied wrapper requests one non-Bala L4 for at most 10 minutes. It enforces the E290 deterministic FP32 environment, caps time and allocator reservation, and checks exact final development endpoints before creating any fresh role.

```sh
stage=/absolute/path/to/stage-v1
manifest=OUTER_MANIFEST_SHA256
fit_root=/absolute/path/to/existing-owner-e290-fits
new_output=/absolute/path/to/fresh-e303-output

sbatch --parsable --output=/absolute/path/to/e303-%j.out "$stage/e303_l4.sbatch" \
  "$stage" "$manifest" "$fit_root" "$new_output"
```

Collect only the sealed `endpoint-replay.json`, `calibration-seal.json`, and `aggregate.json` or the `stop.json` receipt. The terminal prints the aggregate or stop digest. The endpoint seal carries the original stage's 20 exact final metrics. The calibration seal commits the four selected lambda values and calibration-only alignments before assessment. The new aggregate records zero exact supervised-row or input-episode overlaps on admitted roles, both learned feature architectures and all fixed controls. Every bare token row already occurred in E290's covered finite alphabet. The analysis uses generated donor dyads and paired model seeds for its diagnostic intervals and carries forward the original failed E290 competence result.
