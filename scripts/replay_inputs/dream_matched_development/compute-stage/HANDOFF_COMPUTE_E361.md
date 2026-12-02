# E361 DREAM numeric reader handoff

The source archive extracts under compute-stage-v1/. Verify its E361_COMPUTE.sha256 with the out-of-band manifest SHA-256 before use. The old E361 source archive remains unchanged. See COMPUTATIONAL_E361.md for the archived earlier and finalized E359 prospect reconciliation.

Authored identifiers and dialogue/choice text stay owner-local. The registered source projection is already sealed at SHA-256 76ad8d5344fa8ea994af67678f6625700f0254790e5d2ea928026bc1173f048f. The owner runs the following separately for ordinary and letters. Supply absolute E350, E346, and E334 reader-stage paths. Pass the original E314 stage for later model verification. The independent phase bundles must each contain only blind-wire.json and reader-receipt.json. The renderer opens the projected prompts only and uses the original tokenizer offline.

    python3 -B render_e361.py --phase ordinary --source OWNER_PROJECTION --tokenizer EXACT_TOKENIZER \
      --e350 E350_STAGE --e346 E346_STAGE --e334 E334_STAGE --output NEW_ORDINARY_NUMERIC_DIRECTORY \
      --authorization authorized-owner-local-E361-blind-numeric-render

The validated local exact Llama tokenizer was at /private/tmp/kam-day-nov30/llama-tokenizer/model. All four E334 file hashes match. Local test used Python 3.11, tokenizers 0.22.2 and transformers 5.14.0. The offline runtime on this workstation used the conda Python under /Users/jibby2k1/micromamba/envs/neurobench-caiman-1.13.1/bin/python3.11 with /private/tmp/kam-dec01/drop-scalar-benchmark-prospective/pydeps on PYTHONPATH. The generated tokenizer test does not open the official prompts.

Keep the blind wire and reader receipt at mode 0600 under a private directory. For each separately authorized phase, create a mode-0700 results directory. The runner retains the seven E350 slot order and reports generated admission before opening the actual wire. Run on the same non-Bala RTX PRO 6000 class. Keep at most two reader tasks active across the phase arrays. Submit each phase separately and retain all seven terminal packages.

    sbatch e361_reader.sbatch STAGE MANIFEST_SHA PHASE READER_RECEIPT_SHA BLIND RESULTS \
      E350_STAGE E346_STAGE E334_STAGE E314_STAGE PINNED_MODEL_ROOT

After the complete array closes, replay the production qualification on CPU. The qualification emits only matched runtime/manifest evidence, not predictions. The grader requires that independent receipt and the input prediction packages in owner custody and replays the qualification before opening the author data object.

    sbatch e361_qualify.sbatch STAGE MANIFEST_SHA --phase PHASE --reader-receipt-sha256 READER_RECEIPT_SHA \
      --e350 E350_STAGE --e346 E346_STAGE --e334 E334_STAGE --e314 E314_STAGE \
      --blind BLIND --results RESULTS --output NEW_SAFE_QUALIFICATION

The owner ordinary grade command repeats the same latter arguments except the output, and additionally needs --source OWNER_PROJECTION, --tokenizer EXACT_TOKENIZER, --qualification VERIFIED_RECEIPT, --qualification-sha256 RECEIPT_SHA, --author-blob OWNER_0600_DEV_JSON and --authorization authorized-owner-E361-gold-after-seven-ordinary-prediction-seals. Run owner_e361.py on host owner custody, with --output a fresh safe JSON file. Its output includes only aggregate conventional full/withheld metrics, the fixed-seed paired intervals, bootstrap sensitivities and checkpoint receipts.

For later letters, use owner_e361.py with --phase letters, separate completed prediction packages, --authorization authorized-owner-E361-gold-free-E359-six-view-role-seals and --output a fresh mode-0700 role directory. Omit --author-blob. This is a custody partitioner. It commits exact aligned six-view scores and canonical winners under disjoint slope fit, calibration and assessment directories. Only the role-count/digest receipt is safe to export. Keep role payloads and assessment diagnostics owner-private and respect the inherited embargo. The adaptive E359 policy, its held actions and its physical timing remain a subsequent phase.

Replay the generated fixtures with the installed NumPy/PyTorch environment and the three pinned ancestor stages.

    python3 -B fixture_compute_e361.py --e350 E350_STAGE --e346 E346_STAGE --e334 E334_STAGE \
      --tokenizer EXACT_TOKENIZER

The local generated CPU fixture checks a planted positive teacher, exact position-compacted and full-vocabulary outputs, all inherited generated checks, two seven-slot seal rosters, key opening order, complete group pairing, NLL, six aligned layouts and independent role membership. The synthetic reference model runs on CPU. Actual BF16 checkpoint parity is tested only by the future physical generated gates. No native or physical result is part of this package.
