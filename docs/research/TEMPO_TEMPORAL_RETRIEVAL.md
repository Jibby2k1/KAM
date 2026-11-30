# Retrieve evidence across explicit years on three TEMPO domains

TEMPO pairs lengthy Stack Exchange questions with a domain corpus and annotated evidence for individual reasoning steps. Test this source independently of the Mathlib release archive. Use the complete History, History of Science and Mathematics, and Travel corpora. The pinned release supplies **1,051 questions and 747,988 documents**, together with its published query-specific document exclusions. The main comparison keeps the listed exclusions in the search corpus. Report the publisher-filtered convention separately. [EMNLP paper](https://aclanthology.org/2026.emnlp-main.291/) · [Pinned dataset](https://huggingface.co/datasets/tempo26/Tempo/tree/1dba7027d0afa628993c6dd794e9b68c657a6fac)

## Frozen lexical comparison

Run SQLite FTS5 BM25 over each full domain corpus. Set the same 24-token cap for every query view, selecting tokens by corpus frequency and within-view repetition. Tokenize original prose after stripping markup and hyperlinks. Fuse each view's top 40 with reciprocal rank constant 60. Use four inputs.

- **Whole query** searches the original post once.
- **Year branches** add one query per explicit year-shaped token, up to the first three different values if there are at least two. Each combines shared topic words, the words around that year and an explicit vote for the year token.
- **Matched text branches** add the same number of queries using equal-length post regions without explicit years. Compare them with the year branches on the same posts. The original full query remains common to both.
- **Publisher plan** adds up to four author-supplied retrieval action strings. This is a diagnostic that receives extra information about the intended evidence. It measures what the lexical search can do with a decomposition selected by the dataset authors.

Record binary nDCG and gold-document recall at 5, 10, and 20. For posts with at least two nonempty published step gold sets covering the full gold set, measure how many steps have at least one retrieved gold document and how often every step is covered. A document can satisfy more than one annotated step. The step metric uses the released gold labels and does not run the paper's LLM-judged temporal coverage metric. [Evaluator and input hashes](../../scripts/kam_tempo_temporal_retrieval.py)

The primary contrast compares year branches against matched text branches on full-corpus queries with at least two years and audited gold steps. Require at least 40 such questions per domain, a gain of at least three points in all-step recovery with positive paired lower 95% confidence limit, and a paired nDCG lower limit above −1.5 points. Summarize per-domain query-bootstrap intervals and local indexing and ranking costs. The results apply to three complete domain corpora with this portable BM25 configuration.

## Results with all corpus documents eligible

Every published gold document was present in the three complete searched corpora. The examples and step files matched exactly on question and document IDs. Query-level averages below are scaled to 0–100. The last two columns apply to queries whose step groups cover the full gold set. [Verified ranks, step IDs and source hashes](../../results/general_benchmarks_evidence_loss/tempo-lexical-outcomes.json.gz) · [Paired results](../../results/general_benchmarks_evidence_loss/tempo-lexical-summary.json)

| Domain | Questions | Documents | Whole-query nDCG@10 | Year-branch nDCG@10 | Whole-query all steps at 10 | Year-branch all steps at 10 |
|---|---:|---:|---:|---:|---:|---:|
| History | 801 | 356,493 | 17.24 | 17.56 | 18.94% | 19.57% |
| History of Science and Mathematics | 150 | 213,818 | 17.03 | 18.53 | 16.87% | 16.87% |
| Travel | 100 | 177,677 | 7.15 | 7.76 | 9.68% | 9.68% |

History had **68** questions with at least two detected years and audited steps. Year branches moved full step coverage from **13.24% to 16.18%** versus matched text branches, a **+2.94 [−4.41, 10.29] point** change. nDCG increased **+2.60 [−1.53, 7.03] points**. Both missed the frozen gate. The added year branches took **152.67 ms** at the median on these local requests, versus **87.67 ms** for the same number of text searches and **13.57 ms** for a single whole query. The three-arm timing shares the one measured whole-query lookup and includes search and rank fusion. Science and Mathematics had nine eligible questions and Travel three.

For the 322 audited History queries, the baseline top 40 contained at least one gold document for every step on **33.23%** of queries. Pooling the whole, paragraph and year ranks increased this ceiling to **36.34%**. Even adding the publisher plan ranks reached **42.86%**. Travel's whole-query nDCG rose from **7.15** to **9.30** when query-specific exclusion lists were applied. The stricter full-corpus results give a controlled starting point for a dense search comparison. [Coverage floor and relevance-only counterexample](AspectCoverage.lean)

## Locked full-corpus dense comparison

Keep the complete three corpora, the same untouched whole-query lexical baseline, and both exclusion conventions. Use the registered frozen E5-small-v2 encoder at a 512-token query and document cap. Embed every document, hold the normalized FP32 matrix on one RTX PRO 6000, and search the complete matrix by dot product for each original question. Break exact dense ties in source row order. Fuse the lexical and dense top 40 with RRF constant 60. Use no labeled decomposition, fine-tuning, or reasoner-generated query in these three deployable arms. [Dense evaluator](../../scripts/eval_kam_tempo_dense.py) · [HiPerGator launcher](../../slurm/kam_tempo_dense.sbatch)

The primary candidate to improve must gain at least five points in full-corpus all-step recovery at 10, with a positive paired query-bootstrap lower bound, against the unchanged lexical baseline in an audited domain. Report nDCG, full and partial evidence recall, and all-step availability anywhere in the combined top-40 lists. Also log index construction, index storage, and the post-warmup dense query encoding time plus exhaustive ranking on HPG. The local lexical timings use different hardware. The resulting figures describe the two implementations as run.

The first HSM index stopped at the scheduler memory limit. A publisher document contained 44,469,997 characters. Full-text tokenization can process the entire document before the 512-token truncation takes effect. The HSM retry cuts at a WordPiece boundary only after the prefix supplies the full model input, and disables tokenizer parallelism. It preserves the same corpus, tokenizer, embedding checkpoint, query treatment, and retrieval rule. The CPU audit matched two candidate prefix boundaries on **13,111** long texts, matched the original unshortened tokenizer exactly on **12,867** that were practical to tokenize in full, and exercised punctuation, special tokens, Unicode, and unusually long words. HSM never supplied more than 16,384 characters to the encoder on these audited long inputs. Successful original domain runs keep their own exact manifests and HPG timing.

### Complete dense and hybrid results

| Domain | nDCG@10 whole lexical / dense / hybrid | Audited queries | All-step@10 whole lexical / dense / hybrid | All steps in two top-40 lists |
|---|---:|---:|---:|---:|
| History | 17.24 / 22.39 / **24.32** | 322 | 18.94% / 28.26% / **30.43%** | 55.59% |
| History of Science and Mathematics | 17.03 / 13.20 / **19.09** | 83 | 16.87% / 14.46% / **18.07%** | 37.35% |
| Travel | 7.15 / **14.09** / 12.94 | 31 | 9.68% / **12.90%** / 9.68% | 45.16% |

Both dense and hybrid passed the History all-step gate. The hybrid gain was **+11.49 [7.76, 15.53] points** and dense gained **+9.32 [4.66, 14.29]**. Hybrid reached **31.99%** against **21.12%** when applying publisher exclusions. History's two available top-40 lists contain evidence for every step on **55.59%** of the full-corpus annotated queries. The remaining candidate failures and the gap from that ceiling to top-ten ranking are distinct. The other two domains missed the all-step gain threshold. On Travel, dense approximately doubled nDCG while exact all-step gains remained uncertain. The resolver has no generative reader or trained KAM checkpoint. [Full strata and intervals](../../results/general_benchmarks_evidence_loss/tempo-dense-summary.json)

The indexed matrices occupied **0.510, 0.306 and 0.254 GiB** for History, HSM and Travel. Their builds took **421, 184 and 152 seconds**. Warm dense median times were **2.79, 2.47 and 2.52 ms** per question on RTX. These GPU intervals cover dense query encoding and exhaustive scoring. They exclude CPU lexical lookup, transfer from the host, fusion and index build. The benchmarks therefore give separate execution profiles and do not establish matched end-to-end latency. The packed tokenizer excluded excess input for **2,046 HSM documents** before exact model truncation and kept peak measured process memory near **2 GiB**. The original HSM job and its successful retry are both recorded. [Original ranks, model pins and tokenization audit](../../results/general_benchmarks_evidence_loss/tempo-dense-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/tempo-dense-scheduling.txt)

### Candidate coverage and ordering losses

Freeze the completed rankings. Interleave the dense and lexical lists by rank, skipping duplicates, then cap the pool at 10, 20, 30, 40, 60 or 80 unique candidates. For each annotated query, use the gold step labels to find the smallest covering subset. The solver expands a mask of covered steps by one document at a time and retains the minimum count per mask. It agrees with exhaustive subset search on 512 small fixtures. Each query has at most four audited steps. A pool with a witness for every step can therefore supply a complete subset below the ten-document reader budget. These values are oracle ceilings for existing candidates. [Covering-subset property in Lean](AspectCoverage.lean) · [Exact rank replay](../../scripts/analyze_kam_tempo_candidate_depth.py)

| Full-corpus step panel | Actual RRF top-ten hits | Oracle in first 20 unique candidates | Oracle in full top-40-list union | Missing a step even in the full union | All steps present but missing at RRF top ten |
|---|---:|---:|---:|---:|---:|
| History, 322 | 98 | 125 | 179 | 143 | 81 |
| History of Science and Mathematics, 83 | 15 | 21 | 31 | 52 | 16 |
| Travel, 31 | 3 | 7 | 14 | 17 | 11 |

For History, 143 of the 224 top-ten failures (**63.84%**) lack support for a step even in the full union. The remaining 81 failures can be repaired by an oracle using existing candidates. At 20 unique interleaved candidates, oracle recovery is **38.82%**, a **+8.39 [5.28, 11.80] point** gain over the actual top-ten hybrid result. Ten History questions require combining the two lists to cover all steps. Where the full pool covers all steps, the oracle needs one document in 80 cases, two in 83, three in 15 and four in one. A larger or differently sourced candidate pool can address more failures than ranking improvements alone. [Per-question witnesses and both exclusion conventions](../../results/general_benchmarks_evidence_loss/tempo-candidate-depth-summary.json)
