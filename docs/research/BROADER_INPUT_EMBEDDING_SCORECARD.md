# More unique pretraining text at a matched update budget

The same tokenizer, trunk, optimizer, seed pairing and update schedule train 18 models per tape. The broader tape uses 16,384 unique windows from 4,176 new hosts in one pass. The repeated tape uses 5,017 unique windows from 1,024 hosts. The broader tape exposes 0.13% more target bytes and about 0.90% more target tokens. Document coverage and mixture both change.

On four opened evaluation roles at step 2,048, the broader tape did not resolve an increase in input-correction gain or in matched radial gain. The web dot model’s input correction lost an additional 0.01823 bits per byte relative to full untying under the broader tape, with interval [0.01279, 0.02265]. Both training tapes show that the early input-correction advantage shrinks with training.

On 32 previously unscored book-author groups and 32 revision-pinned encyclopedia articles, all predeclared two-source improvement and compact-replacement decisions missed. With broader training, the input correction has positive point gains over tied on books and negative ones on encyclopedia articles under both attention types. The intervals leave those individual effects unresolved. The comparative radial gains and the differences between data regimes are also unresolved. [Gutenberg catalog](https://www.gutenberg.org/ebooks/offline_catalogs.html) · [MediaWiki revision API](https://www.mediawiki.org/wiki/API:Revisions)

All effects are bits per raw byte with simultaneous paired seed-and-group intervals. Positive input gain favors input correction over tying, positive cost favors full untying, and positive radial gain favors radial over dot under the input correction.

## Books

32 groups and 65,532 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| broader-minus-repeat/dot/input_cost_vs_untied | +0.03522 | [-0.09248, +0.10335] |
| broader-minus-repeat/dot/input_gain | +0.02753 | [-0.04833, +0.10029] |
| broader-minus-repeat/input_radial_gain | +0.02795 | [-0.04497, +0.14439] |
| broader-minus-repeat/radial/input_cost_vs_untied | -0.00192 | [-0.09678, +0.11999] |
| broader-minus-repeat/radial/input_gain | +0.00736 | [-0.06258, +0.06284] |
| broader/dot/input_cost_vs_untied | +0.01396 | [-0.08650, +0.10553] |
| broader/dot/input_gain | +0.07860 | [-0.00780, +0.18665] |
| broader/input_radial_gain | -0.00153 | [-0.06790, +0.08407] |
| broader/radial/input_cost_vs_untied | +0.00471 | [-0.08880, +0.13154] |
| broader/radial/input_gain | +0.07952 | [-0.02438, +0.17003] |
| repeat/dot/input_cost_vs_untied | -0.02126 | [-0.07495, +0.03063] |
| repeat/dot/input_gain | +0.05108 | [-0.04924, +0.11226] |
| repeat/input_radial_gain | -0.02948 | [-0.06397, +0.01615] |
| repeat/radial/input_cost_vs_untied | +0.00663 | [-0.05883, +0.10942] |
| repeat/radial/input_gain | +0.07216 | [+0.02664, +0.13855] |

## Encyclopedia

32 groups and 65,532 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| broader-minus-repeat/dot/input_cost_vs_untied | -0.00145 | [-0.05703, +0.02386] |
| broader-minus-repeat/dot/input_gain | +0.00475 | [-0.03691, +0.05034] |
| broader-minus-repeat/input_radial_gain | +0.01980 | [-0.03310, +0.11793] |
| broader-minus-repeat/radial/input_cost_vs_untied | -0.03339 | [-0.17003, +0.02401] |
| broader-minus-repeat/radial/input_gain | +0.00571 | [-0.03433, +0.08525] |
| broader/dot/input_cost_vs_untied | +0.03432 | [-0.04284, +0.07667] |
| broader/dot/input_gain | -0.04738 | [-0.18218, +0.02062] |
| broader/input_radial_gain | +0.02797 | [-0.03019, +0.12535] |
| broader/radial/input_cost_vs_untied | -0.01193 | [-0.12121, +0.04231] |
| broader/radial/input_gain | -0.02019 | [-0.11903, +0.03125] |
| repeat/dot/input_cost_vs_untied | +0.03578 | [-0.00361, +0.09778] |
| repeat/dot/input_gain | -0.05213 | [-0.16307, +0.00976] |
| repeat/input_radial_gain | +0.00817 | [-0.01117, +0.05023] |
| repeat/radial/input_cost_vs_untied | +0.02146 | [-0.03778, +0.07161] |
| repeat/radial/input_gain | -0.02591 | [-0.09882, +0.01379] |

[Opened comparison at 256 and 2,048 updates](BROADER_INPUT_EMBEDDING_OPENED.json) · [Independent evaluation aggregate](BROADER_INPUT_EMBEDDING_HELD.json)

HPG fit array 55025497, opened scoring 55025498, and independent scoring 55026710 completed. All 36 training receipt hashes and the held source-lock hash match the records.
