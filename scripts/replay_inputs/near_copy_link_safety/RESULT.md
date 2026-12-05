# Near-copy detection helps the read and merges distinct reports

A learned grouping rule improves source-matching loss when an archive adds a noisy copy of an existing distractor. On **167 held NEWS-COPY panels**, its gain over the best development-selected lexical rule is **0.05192 [0.03456, 0.07048] nats per panel**. It also merges distinct reports in **31 of 167** matched controls, so it fails the prespecified safety criterion. A cutoff that meets 98% precision on development reaches **91.59%** on the held neighbor edges. [Paper and source collection](https://arxiv.org/abs/2210.04261)

![Four panels show the learned link score, the two controlled read outcomes, the trade-off between missed copies and false merges, and the high false-merge rates on an external semantic stress test.](../../../docs/demo/media/near-copy-tradeoff.png)

## Natural articles with a controlled addition

NEWS-COPY contains annotated copies of historical news reports with naturally varying OCR and editions. Use 73,351 retained labeled training pairs to fit both classifiers. The June 1955 full-day development data selects normalized edit similarity as the lexical reference and a five-seed 12-hidden-unit SiLU ensemble as the learned rule. Hold out full-day articles from January 1930 and March 1974. The pinned dataset splits share no exactly normalized article body after filtering. The training mirror has no article provenance IDs, so the separation check covers bodies rather than all unobserved lineage, and the cross-period test is retrospective. The held outcome evaluates the publisher's version-identity labels. Siblings can still express different facts. [Frozen benchmark protocol and decision](PROTOCOL.md)

Each panel begins with a query, a known copy of its report and a similarly ranked report from a different family. Keep all original scores fixed while adding either an alternate OCR version of the distractor or a distinct report with matched query similarity. Within the held panels, no annotated family is reused. Bootstrap panels within the two observed periods, with **140** panels from 1930 and **27** from 1974. This does not estimate uncertainty across randomly sampled historical periods.

| Held policy | Loss when a near-copy is added | Loss when a distinct record is added | Near-copies missed | Distinct-source panels falsely merged |
| --- | ---: | ---: | ---: | ---: |
| Flat or exact-text grouping | 0.38291 | 0.38438 | 100.0% | 0.0% |
| Edit similarity, complete link | 0.29992 | 0.38612 | 38.9% | 7.8% |
| Learned complete link | 0.24800 | 0.39412 | 6.0% | 18.6% |
| Learned single link | 0.25805 | 0.39017 | 4.8% | 18.6% |
| Annotated-origin oracle | 0.22608 | 0.38438 | 0.0% | 0.0% |

All log losses are nats per panel. On the matched distinct additions, the learned complete-link policy has **+0.00974 [0.00101, 0.01930]** excess loss versus flat. The upper bound exceeds the 0.01 allowance. Its false merges also exceed the 1% requirement. With a copy added, complete link reduces false grouping from 13.2% under single link to 7.2%. This comes with one additional missed-copy panel. The held link average precision is **98.34%** for SiLU and **98.62%** for the learned linear classifier over the same 12 features. The experiment gives no held advantage to adding nonlinearity to the link head. The heads have different parameter counts. [Full held outcomes](held.json) · [Development decisions](dev-seal.json)

## When an incorrect grouping leaves the score unchanged

With two positive masses $a,b$, putting their two records in one group divides both masses by two. The first record's probability stays $a/(a+b)$. The learned method erroneously joins **21 of 167** clean pairs even though their clean log scores are exactly unchanged. Add a third record of mass $c$ that remains separate. The grouped probability on the first record then becomes $a/(a+b+2c)$, below the ungrouped $a/(a+b+c)$ whenever $a,c>0$. This explains why a clean log-loss check alone can miss a harmful merge.

Lean verifies the two- and three-record identities, a simple threshold chain counterexample, and an exact complete-link statement conditional on valid provenance matches. Complete link prevents a threshold chain from making below-cutoff endpoints one group. Incorrect edges can still create incorrect groups. [Five Lean statements](MergeSafety.lean) · [Compiler and axiom log](lean-verification.txt)

## Frozen error repair

A separate post hoc intervention changes only individual edges, preserving all unaffected edge scores and retraining no parameters. Removing the false links from the learned grouping recovers **0.01374 [0.00534, 0.02421]** nats per near-copy panel. Adding the missed true links, with incorrect links still present, recovers **0.00818 [0.00219, 0.01586]**. Repairing both recovers **0.02192 [0.01133, 0.03418]**, the observed gap to the annotated-origin oracle. On the distinct-source panels, removing false links recovers the full measured excess loss. These repairs use the labeled graph and identify which edges cause loss at frozen read weights. [Repair protocol](LINK_DIAGNOSTIC.md) · [Paired effects](link-diagnostic.json)

## The link score does not transfer as a meaning check

With no refitting, the NEWS-COPY SiLU cutoff links **3,734 of 4,464** human-labeled PAWS-Wiki non-paraphrases, or **83.65%**. On the 600 non-paraphrases with the same normalized word multiset the rate is **86.50%**. The edit rule falsely links 91.42% of all non-paraphrases. PAWS uses shorter sentences and a semantic equivalence label. This test exposes the cost of treating OCR-copy evidence as a sentence-level truth-preservation check. It does not measure whether those sentences share source lineage. [PAWS dataset](https://github.com/google-research-datasets/paws) · [Frozen transfer scores](paws.json)

## Replay

The source receipts pin [NEWS-COPY train at 300c691](https://huggingface.co/datasets/chenghao/NEWS-COPY-train/tree/300c6911031aec2a0a666da10633e3030088f2c7), [NEWS-COPY full-day evaluations at 8886f0e](https://huggingface.co/datasets/chenghao/NEWS-COPY-eval/tree/8886f0e7b5c7f59690641c0c007f3a285d8a97a3), and [PAWS-Wiki at 161ece9](https://huggingface.co/datasets/google-research-datasets/paws/tree/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final). Save the three near-copy Parquet assets as `raw/train.parquet`, `raw/dev.parquet`, and `raw/held.parquet`. Save the PAWS labeled-final test asset as `raw/paws/test.parquet`. The replay checks hashes and uses Python with NumPy, SciPy, scikit-learn, RapidFuzz, PyArrow, and Torch. The local independent fit, news holdout and PAWS replay reproduce the archived JSONs byte for byte. Only aggregate measurements, public source pins, anonymous score coordinates and fitted parameters are released.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c PRE_FIT.sha256
shasum -a 256 -c PAWS_EXECUTION.sha256
python3 study.py fit raw replay-seal.json
python3 study.py held raw replay-held.json --seal replay-seal.json
python3 paws.py raw/paws/test.parquet replay-seal.json replay-paws.json
cmp dev-seal.json replay-seal.json
cmp held.json replay-held.json
cmp paws.json replay-paws.json
```

For the separate edge intervention, run `python3 link_diagnostic.py raw dev-seal.json held.json replay-link-diagnostic.json`. The script checks that the untouched and fully corrected predictions reproduce the original held learned and oracle losses.
