# E654 independent crossed-recipient grade

The grader uses the E649 prospective and exact E644 physical parent. The E644 outcome was below the one-logit practical floor despite technical and stock competence. That parent result does not determine either crossed effect.

## Physical and source binding

Use an externally pinned assembled E654 stage and source. The grader verifies its independent manifest and the authorized publisher code before importing the source loader. The exact parent, source, role, positive commissioning gate for assessment, worker commitments, technical receipt, dose records, score receipt and compact data all authenticate before the owner-key loader is called.

The score directory contains exactly technical.safe.json, score.safe.json and compact.private.npz. The compact ZIP has one uncompressed menu_logits NPY containing finite BF16-representable little-endian float32 words. Axes are arm, family, recipient layout, mirror, query, world, and ascending menu token ID. Commissioning returns one arm with 64 families. Assessment returns five arms with 128 families. The arm labels are baseline, early-source-early, early-source-late, late-source-early, late-source-late.

Dose admission independently reconstructs the blind balanced-stratum order and all complete pairing denominators. It checks each of 14 coordinates and eight strata, the registered 95% and 90% engagement, all four writes per admitted match or no-op, the exact squared ratio/cosine/chord envelopes, shared source alpha, lane moments and original source-direction angle counts. Exact raw host and issued-state bit checks are attested by the pinned physical stage. The grader verifies full-logit canary count, geometry, mask hash, timing, memory, clock formula, complete B8 call plans and a projection below 1,800 seconds. It then checks the owner key's independent source attestation, all target complements and strata.

## Scientific arithmetic

For each absolute band, recode layout and source labels in menu/neutral order. Subtract the edited correct-aligned menu gap from the same recipient's baseline gap. Average the paired worlds and both mirrors, then both queries where requested. The exact dyadic family columns retain all four cell effects, pooled and sliced D/H/I and d_M/d_N, and the old diagonal. The grader checks old_diagonal = D + H and d_M/N = D ± I family by family. Opposite-world donor following requires a strictly negative correct-aligned post-edit gap. Ties earn zero strict credit.

Family metric units are 1/(32 × BF16 common dyadic denominator). All 65,536 PCG64 draws use seed 649109 with 16 families per each of eight strata and common indices across contrasts. Exact integer summation, integer limbs when necessary, and exact linear quantile interpolation determine the 12 registered one-sided 1/240 lower bounds. Equal-tail 95% intervals are descriptive. Commissioning evaluates the stock floor 48/64 and preserves the exact engineering and dose requirements. Assessment uses 96/128 and holds science thresholds to the frozen positives, interaction, equivalence and one-logit-exclusion rules. All scientific output is aggregated.

## Owner execution

    python3.11 -B source/grade_e654.py \
      --role ROLE --stage-sha256 E654_STAGE --source-sha256 E654_SOURCE \
      --worker OWNER_LOCAL_WORKER_DIR --worker-sha256 WORKER_RECEIPT_SHA \
      --owner OWNER_LOCAL_KEY_DIR --owner-receipt-sha256 OWNER_RECEIPT_SHA \
      --tokenizer PINNED_TOKENIZER_DIR --e644-safe EXACT_E644_SAFE_GRADE \
      --scores OWNER_LOCAL_COMPACT_RETURN --technical-sha256 TECH_SHA \
      --score-sha256 SCORE_SHA --menu-logits-sha256 NPZ_SHA --output FRESH_SAFE_DESTINATION

Assessment additionally requires --commissioning-grade and --commissioning-grade-sha256. The new output path is owner-only and receives one aggregate and its checksum. The grade never emits owner rows, source identities or score arrays.

## Generated replay

    shasum -a 256 -c E654_GRADE.sha256
    python3.11 -B fixture_grade_e654.py > /tmp/e654-generated-grade.safe.json
    cmp grade-generated-e654.safe.json /tmp/e654-generated-grade.safe.json

Inside the assembled stage, the same fixture can use --cross-check-worker to compare both compact roles to the physical publisher. The standalone mock verifies 12,160 independent Fraction family contrasts, full-range exact resampling, both ingress shapes, the exact boundaries, and 15 malformed inputs that cannot access the owner key. It needs no role or checkpoint files.
