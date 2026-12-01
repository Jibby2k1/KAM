# Exact incremental GTR candidate embeddings on Metal

Token-length bucketing changed the order of two top-128 rows in each ranker. This separate test keeps the reference batch shape for every candidate. It reuses a vector only when the profile text digest, original batch size, padding width, model, tokenizer and numeric environment match. It groups missing candidates into calls with the same reference shape and restores the original candidate row order. The timed reuse path includes authentication and loading of the prior cache, target tokenization, sorting, assembly and encoding missing rows. [Earlier cold-build comparison](../debian_gtr_token_bucketing/README.md) · [Frozen incremental protocol](protocol.json)

The earlier candidate bank populated a **114.45 MB** vector file. Building that earlier cache took **193.16 s**, with **1.72 s** for verification and writing. When building the later bank, **22,329** of **37,443** vectors were reused and **15,114** were recomputed. Allocated input positions fell from **1,905,091** to **1,091,779**.

| Order | Rebuild reference | Incremental reuse | Wall time saved |
| --- | ---: | ---: | ---: |
| Reference then reuse | 205.17 s | 143.80 s | 29.91% |
| Reuse then reference | 292.15 s | 161.43 s | 44.74% |

Both comparisons preserved all **28,756,224** FP32 embedding values and the full ordered top 128 on all **760** requests under both scorers. Device timing varied across orders. The result supports reuse for this measured overnight archive update on one Metal device with a compatible prior cache. It measures the candidate build before query serving. [Paired timings and exact comparisons](../../../results/general_benchmarks_evidence_loss/ld-debian-gtr-exact-incremental-metal.json)

In a separate generated test, all eight padded widths preserved bitwise outputs when peers changed and preserved rows moved within the same shape. Adding eight padded positions changed outputs for some rows. This motivates the shape key, with full empirical validation for the signed development bank. [Generated comparison](fixture-receipt.json) · [CPU shape analysis](shape-estimate.json)

Run `python3.11 -B scripts/replay_inputs/debian_gtr_exact_incremental_cache/verify_public.py` to verify the aggregate. The original `replay.py` takes checkout, earlier and later sealed metadata workspaces, offline assets, and a fresh output file as arguments. It needs the exact opaque input commitments and a verified Metal environment. The replay creates the private cache next to its output. The package contains aggregate measurements and hashes only. [Scope fingerprints](publication-manifest.json)
