# Independent evaluation of gradient-aligned initialization

The frozen 2,048-update models were evaluated on two new panels. The book panel contains 32 Gutenberg author groups. The encyclopedia panel contains 32 pinned English Wikipedia article revisions. The source intake excludes earlier candidate authors and page IDs and screens normalized byte spans against both fit tapes and prior evaluation windows. [Gutenberg catalog](https://www.gutenberg.org/ebooks/offline_catalogs.html) · [MediaWiki revision API](https://www.mediawiki.org/wiki/API:Revisions)

The aligned initializer misses the locked two-source gate. It clears the 0.005 bits-per-byte margin against both matched initializers on encyclopedia articles. On books the corresponding point gains are positive, with intervals spanning zero. Aligned beats tying on books, with the encyclopedia comparison unresolved. Against fully untied models, the point estimates favor aligned on both panels and both intervals include zero.

Positive gain favors aligned initialization. For cost versus untied, positive favors untied. The intervals use joint paired seed and source-group resampling across both publishers and all four contrasts.

## Books

32 groups and 65,528 scored bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | -0.03700 | [-0.10764, +0.03036] |
| aligned_gain_over_random | +0.05497 | [-0.00321, +0.14989] |
| aligned_gain_over_shuffled | +0.04666 | [-0.05807, +0.12100] |
| aligned_gain_over_tied | +0.12509 | [+0.06429, +0.18464] |

## Encyclopedia

32 groups and 65,532 scored bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| aligned_cost_vs_untied | -0.06817 | [-0.21069, +0.01021] |
| aligned_gain_over_random | +0.07187 | [+0.01703, +0.20545] |
| aligned_gain_over_shuffled | +0.08371 | [+0.02597, +0.20571] |
| aligned_gain_over_tied | +0.03291 | [-0.05521, +0.12289] |

HPG job 55031244 completed. All 15 fit receipt hashes, the opened-gate receipt and the fresh-source seal matched. Independent CPU aggregation reproduced all eight intervals. Fresh seal SHA-256 `9167ca38fc4e9c11814e6ee051972682d71e6aa320bb4cf0641135b5a1a226da`.
