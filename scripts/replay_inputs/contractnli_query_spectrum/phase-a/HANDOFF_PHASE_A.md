# E438 Phase A · Query-only geometry handoff

This workflow reads the exact E430 fit-only selection JSON plus two original numeric bundles. It authenticates immutable file SHA256 commitments. It decodes only `query`, `query_sequence_indptr`, `query_tokens` and `query_reference`, with no candidate, lexical, label, checkpoint, official development, or test argument. Candidate NPZ archive bytes are hashed for integrity but their records are never decoded. The paths must resolve to their original 0700 owner directories. File and array shapes bind the 17 matched token identities, 2,814 fit and 716 tuning questions, and frozen E419 E5 configuration.

```sh
shasum -a 256 -c PHASE_A.sha256
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3.11 -B fixture_spectrum_e438.py
```

On a managed HPG account, if separately authorized, use one CPU without GPUs. The wrapper selects no account or partition. Use absolute owner-local paths. The exact parent receipt SHA is `c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247`.

```sh
sbatch --account=AUTHORIZED_ACCOUNT --partition=CPU_PARTITION run_spectrum_e438.sbatch \
  "$STAGE" "$MANIFEST_SHA" "$E430_SELECTION_SAFE" "$E430_FIT_BUNDLE" "$E430_TUNING_BUNDLE" "$NEW_OUTPUT"
```

A geometry stop is recorded as a completed diagnostic. It releases no private lift and supplies no training estimate. The only publishable density artifact is `geometry.safe.json`, with rank/conditioning, PSD spectral agreement, pairwise census, score-lift arithmetic and inter-role drift. Keep `lift.owner-private.npz` in the same 0700 custody. No native call has been made by the author of this stage. The matched optimizer follow-up is independently gated.
