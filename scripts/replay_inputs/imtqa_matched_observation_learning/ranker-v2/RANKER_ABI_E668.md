# E668 frozen diagonal ranker

This component implements the locked E668 prospect and the independently sealed E668 source projection. The generated fixture uses exact fake feature carriers with the original dimensions and no native text or model. The real entry points are owner-local and have separate fit and assessment arguments. Assessment validates an externally provided, complete fit/tune lock before it opens blind assessment inputs. Neither command has an owner-key argument.

## Numerical contract

Inherit the exact E665 multilingual E5 CPU tokenizer/encoder, its six offline files, masked mean and unit normalization, and its repeat/duplicate canary. The immutable score anchor is the same binary64 `math.fsum` over products of the stored binary32 features. Each supervised feature contrast uses the difference of the exact per-coordinate query–key products. Candidate-bank centering weights every fit query equally and every candidate in a bank equally. No tuning or assessment feature enters the chart, radius, step or solver.

Full covariance bounds use exact integer-valued binary64 limb contractions with every possible partial sum below 2^53. Outward quantization residuals enclose the original input products. A reconstruction plus near-orthogonality bound encloses the eigenspectrum by polar/SVD and Weyl inequalities. The cutoff is the frozen 64-column cap and relative 1e-8 floor; an uncertifiable floor or tie boundary stops. The fit records the actual stored binary64 chart and independently certified whitening deviation.

Run exactly 8,192 projected gradient steps in FP64 with a common curvature bound and guarded radius. Each fit must be exactly inside the certified radius, reach its relative 1e-6 boundary, and independently match the centered served fit score RMS to the target and other arms at relative 1e-6. Directed interval arithmetic and correctly rounded Decimal exponentials/logarithms bound the actual pairwise logistic derivatives. The convex ball gap plus a Lipschitz bound that transports to the stored served scores must be at most 1e-7. The comparison uses the exact stored chart and baseline; claims about an infinite-precision E5 model lie outside that numeric contract.

The served map uses the prior score `s0` plus `math.fsum((q*k)*w)` over the stored FP64 diagonal residual. In each role an input atom ID commits exact identical candidate token tuples. Ties sort by original local ordinal. Unweighted paired dyad and actual anchored gradient norms are fit diagnostics. The fitted output and tune diagnostics are not optimized for any held outcome.

## Private fit stage and holdout separation

Role input paths are the E668 source authority's owner-local fit and tune directories. Their explicit external receipt pins authenticate the captions, banks and fit/tune labels. The ranker independently expands the edge list, exact query/gold/negative per-bank counts and complete lane shape, and checks it against the source authority's ordering. The fit stage has no held path.

Fit success writes exactly `fit.private.npz` and `fit.lock.safe.json` at mode 0600 under the fresh supplied mode-0700 output. The NPZ arrays in order are `basis:<f8[384,r]`, `u:<f8[3,r]`, `w:<f8[3,384]` for chart dimension r. Fit arm order is `row-rival-only,column-rival-only,mixed`. The fit receipt schema is the function `fit_stage` in the runner. A failed numeric fit writes only a closed diagnostic receipt, leaving no fit weights eligible for held scoring. A successful tune report records complete-bank and lane counts, worst-margin means, the fixed three schedule losses under all four scorers, and centered RMS. It performs no selection.

Assessment authenticates the positive fit lock, its stage, feature receipts and complete private coefficient NPZ before invoking the independent blind worker loader. It requires no assessment supervision and performs only inherited frozen encoding and score readout. The score arrays in the private NPZ are, in order, `scores:<f8[4,N]`, `ranked_ordinals:<i4[4,N]`, `candidate_indptr:<i8[153]`, `atom_ref:<i4[N]`. N is exactly 6,706. The four rows are base, row, column and mixed. The two floating arm states row and column correspond to the named rival-only fit arms. Local ranks preserve every original candidate ordinal. The output carries no held target, lane, component or text.

Each role's feature receipt records exact six-asset provenance, trained package versions and repeat/leak-free canary, physical token-bucket counts and digests of dense component feature rows, untouched baseline, candidate pointer and atom IDs. The array digest is SHA-256 of the ASCII string formed by NumPy dtype.str, a bar, NumPy tuple shape, and newline, followed by exact contiguous buffer bytes. Atom IDs are zero-based lexicographic order of the distinct exact E5 candidate token tuples in that role. This is independent of fits and labels. The separate owner grader authenticates the receipts and final scores before reading its key.

## Runbook

The positive `fit.lock.safe.json` SHA must be independently collected before issuing the assessment command. Keep output under an existing owner-mode-0700 directory. The originating E665 and E668 source stage directories must be exact detached source copies, and model assets must satisfy the local E665 lock.

~~~sh
python3.11 -B run_e668.py \
  --source-stage "$SOURCE_STAGE" --e665-stage "$E665_STAGE" --assets "$E665_ASSETS" \
  --output "$NEW_FIT_DIR" --stage-sha256 "$RANKER_STAGE_PIN" fit \
  --fit-worker "$FIT_WORKER" --fit-role-receipt-sha256 "$FIT_ROLE_PIN" \
  --tune-worker "$TUNE_WORKER" --tune-role-receipt-sha256 "$TUNE_ROLE_PIN"

python3.11 -B run_e668.py \
  --source-stage "$SOURCE_STAGE" --e665-stage "$E665_STAGE" --assets "$E665_ASSETS" \
  --output "$NEW_SCORE_DIR" --stage-sha256 "$RANKER_STAGE_PIN" assessment \
  --fit-dir "$NEW_FIT_DIR" --fit-lock-sha256 "$AUTHORIZED_FIT_PIN" \
  --assessment-worker "$ASSESSMENT_WORKER" --assessment-role-receipt-sha256 "$ASSESSMENT_ROLE_PIN"
~~~

The generated local replay uses Python 3.11 and NumPy. The exact certificates and fixed shape are deterministic within a supported runtime; wall clocks and last bits of intermediate linear algebra may differ across BLAS implementations. The generated acceptance fixture checks certified bounds and the exact structural properties directly. Neither the prospect nor source bundle supplies authorization to open native roles.
