# Where the JOSS test came from

**The test covers 227 research software papers, one per publication date, from the Journal of Open Source Software (JOSS).** We evaluate each method on the same 306,649 target tokens per seed. The test asks whether a fixed rule for combining short and long memory matches transfers to one technical publisher outside the recorded development sources.

The original date check failed. We corrected the interpretation of one XML field before scoring, preserved the original exclusions and verified every selected publication date against the journal's deposit. All reported JOSS results use this second version.

## Source and credit

Credit goes to the authors of the 2025 JOSS papers and to Open Journals for maintaining the [publication archive](https://github.com/openjournals/joss-papers/tree/c0b74fd1ce8702846d23a03c14474c0030a25a27). The journal describes [its archiving practice](https://blog.joss.theoj.org/2021/02/JOSS-POSI) and [its licensing policy](https://joss.theoj.org/about). Authors retain copyright in their papers, which JOSS publishes under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). JOSS specifies the MIT license for code snippets in the papers. The software packages discussed in them have their own licenses.

We used the [Crossref journal query for 2025](https://api.crossref.org/journals/2475-9066/works?filter=from-pub-date:2025-01-01,until-pub-date:2025-12-31&select=DOI,title,author,published,license,resource,type&rows=1000) for publication dates, canonical links, credits and rights metadata. The [date filters](https://www.crossref.org/documentation/retrieve-metadata/rest-api/rest-api-filters/) include both endpoints. At collection, all 529 records declared immediate CC BY 4.0 terms for the version of record and for text and data mining. The live index can change. We fixed the archive at commit `c0b74fd1ce8702846d23a03c14474c0030a25a27` and verified the [file listing](https://api.github.com/repos/openjournals/joss-papers/git/trees/c0b74fd1ce8702846d23a03c14474c0030a25a27?recursive=1) against the [commit's tree](https://api.github.com/repos/openjournals/joss-papers/git/commits/c0b74fd1ce8702846d23a03c14474c0030a25a27). We matched the byte lengths and Git object hashes of all 239 selected article XML files and their 239 corresponding Crossref deposits.

The study extracted prose, normalized whitespace and divided the text into prediction windows. This open-access report shares aggregate measurements. It omits article text, token sequences, individual identifiers and per-paper results. The source links above lead to the authors' original records.

## How the sample was chosen

We fixed the article roster before collecting the article bodies. We required a permanent identifier, a canonical JOSS URL, a complete date, a title, identifiable authors and the license records above. For each eligible day we took the lexicographically smallest SHA-256 digest of the UTF-8 string `kam-two-publishers-v1:` followed by the canonical URL. This gives each day at most one paper. We never replaced a rejected paper or selected a paper by its prediction loss.

| Stage | Count |
|---|---:|
| Distinct papers in the 2025 index | 529 |
| Distinct publication days in the index | 240 |
| Excluded for ambiguous authorship | 2 |
| Other papers omitted by the one-per-day rule | 288 |
| Selected before collection | 239 |
| Excluded by the corrected intake for insufficient prose | 11 |
| Excluded as a possible reprint | 1 |
| **Final papers and dates** | **227** |
| Months represented | 12 |
| Connected groups of papers sharing authors | 211 |
| Paired prediction windows | 2,567 |
| Target bytes | 657,152 |
| **Target tokens per method per seed** | **306,649** |
| Target tokens using only the first retained window per article | 27,096 |

Admission required at least 48 distinct dates, all 12 months, at least 20 connected author groups and at least 20,000 target tokens. Every retained paper yielded at least one eligible window.

## Why the date check changed

The original check compared the article’s `pub-date` in Journal Article Tag Suite (JATS) XML with the publication day in Crossref. Whenever JATS gave a complete numeric date, the two had to agree. Of the 239 selected papers, 215 had earlier dates in JATS, five matched and 19 lacked a complete numeric date. Rejecting the 215 mismatches and then removing one short article and one possible reprint left **22 papers**, below the 48-date threshold.

The [JOSS manuscript instructions](https://joss.readthedocs.io/en/latest/paper.html) ask authors to supply a date. The journal separately [deposits accepted work with Crossref](https://joss.readthedocs.io/en/latest/submitting.html). We checked which date the publisher's typesetting system, Inara, writes to each format. Its published test fixture assigns distinct dates to the fields. The dates below come from that software fixture, outside the evaluation sample.

| Test fixture field | Date | Primary evidence |
|---|---|---|
| Author-entered manuscript date | 2022-06-29 | [Markdown input](https://github.com/openjournals/inara/blob/ff8925651ecced72f70be5c031cb41c4a73c3dd3/example/paper.md#L28) |
| Submission date | 2020-01-01 | [Journal metadata](https://github.com/openjournals/inara/blob/ff8925651ecced72f70be5c031cb41c4a73c3dd3/test/metadata.yaml#L30-L31) |
| Publication date | 2020-05-23 | [Journal metadata](https://github.com/openjournals/inara/blob/ff8925651ecced72f70be5c031cb41c4a73c3dd3/test/metadata.yaml#L30-L31) |
| Generated JATS `pub-date` | 2022-06-29 | [JATS output](https://github.com/openjournals/inara/blob/ff8925651ecced72f70be5c031cb41c4a73c3dd3/test/expected-pub/paper.jats/paper.jats#L79-L83) |
| Generated Crossref publication date | 2020-05-23 | [Crossref output](https://github.com/openjournals/inara/blob/ff8925651ecced72f70be5c031cb41c4a73c3dd3/test/expected-pub/paper.crossref#L74-L78) |

Inara [derives day, month and year from the journal's publication field](https://github.com/openjournals/inara/blob/ff8925651ecced72f70be5c031cb41c4a73c3dd3/data/filters/time.lua#L35-L46) for the [Crossref template](https://github.com/openjournals/inara/blob/0769697dcf028a0bf876a188f20ac3ff9ff46bb1/data/templates/default.crossref#L79-L83). Its [JATS writer](https://github.com/openjournals/inara/blob/0769697dcf028a0bf876a188f20ac3ff9ff46bb1/data/custom/jats.lua#L40-L43) uses Pandoc's [document date](https://github.com/jgm/pandoc/blob/b1cce4404b8c66bebe391a4e341204e1255bb039/data/templates/article.jats_publishing). The fixture shows why the JATS field alone cannot establish publication or submission time. We did not establish the precise compiler build used for every paper.

**Version 2 changed only the check on publication dates.** After spotting the discrepancy and before applying the correction or scoring any predictions, we recorded a separate rule. We kept all 239 selected DOIs and their preselected dates. We required each DOI and publication day to match the journal's archived article-level Crossref XML. We also checked that the license took effect on the same day. All 239 passed. Both records originate with the publisher, so this verifies consistency across representations. We retained the same ordering, extraction rules, overlap tests and admission thresholds. The corrected intake kept the original 22 papers and recovered 205 of the 215 date exclusions. The other ten were too short.

## What counts as evidence and as a duplicate

**Text.** We kept main-body paragraphs of at least 45 characters, collapsed whitespace and removed marked material such as reference sections, acknowledgments, figures, tables, formulas, explicit code blocks and displayed URLs. We deduplicated paragraphs within each article and checked for normalized repetitions across articles. Each article needed at least 2,560 UTF-8 bytes and 40 occurrences of common English words after filtering. All retained articles also matched the recorded DOI, normalized title, author sequence and license.

**Technical language.** Rendered citations and inline typography remain. Of 2,271 retained paragraphs, 969 contain monospace text. Among those spans, 2,274 resemble identifiers and 37 contain an opening parenthesis. These may include package names and code snippets. Success on repeated technical terms need not imply comparable gains in conversation or general prose.

**Window construction.** The earlier memory bank immediately precedes the ordinary prefix. We used a 256-byte stride, adjusted boundaries to avoid splitting UTF-8 characters and required exactly 256 target bytes. We ranked candidate windows by the same salted hash applied to the earlier text concatenated with the target. We examined at most 30 candidates per paper and retained up to 12. Selection by this fixed hash uses the text offline. The retrieval rule sees only the visible prefix and earlier bank when predicting a token.

| Segment | Allowed bytes | Observed bytes | Observed tokens |
|---|---:|---:|---:|
| Earlier bank | 510–515 | 510–514 | 196–356 |
| Ordinary prefix | 509–512 | 510–512 | 194–356 |
| Target | 256 | 256 | 306,649 in total |

Both views share the exact ordinary prefix and target token IDs, with byte coordinates aligned after the added bank. We checked the beginning-of-sequence marker and required a short-view target offset above 98. Different views of a target count once per prediction method and seed.

**Prior sources.** We checked 43 recorded data roles through the earlier Programming Historian evaluation, comprising 181,347 rows. These are archive entries, and multiple roles can reuse data. No recorded source matched the journal's domain family, including the available hashed aliases. We found no collision with 493 recorded title keys or 565 author-name keys. Names were normalized to ASCII alphanumeric tokens and compared by full name and first plus last tokens. The checks cannot rule out aliases, missing bylines, unrelated people sharing a name, paraphrases, unregistered copies or unknown upstream training exposure.

**Overlap.** We reconstructed historical text from the fixed tokenizer and verified the recorded byte hashes. We rejected a candidate if any contiguous 64-byte span of its case-folded, whitespace-collapsed text or any sequence of 13 consecutive case-folded words matched the history or an earlier retained article. Eight candidate windows failed the cross-article check. Final targets were unique by exact bytes, normalized text using NFKC, case folding and whitespace collapse, and token sequence. Each target occurred once in its article. Target byte intervals within an article were disjoint. A second implementation reproduced the ordered short and extended input hashes, date groups and target counts.

## How much independent evidence is there?

Prefixes can overlap within a paper. In 2,273 of the 2,567 windows, the target passage becomes visible as context for a later passage in the same article. There are 5,783 such occurrences. A preceding passage is available only when predicting later text. Treating all 306,649 tokens as independent observations would understate the dependence.

The primary comparison resamples whole publication days, each with one paper, keeping methods and seeds paired. Month, connected-author and first-window analyses check sensitivity to grouping and repeated context. The first window means the first retained in the fixed hash order. We linked papers sharing a normalized name or ORCID and kept transitive links even through a subsequently excluded paper. The 227 retained papers form 196 singletons, 14 pairs and one triple. These sensitivity checks use the same source and cannot serve as independent replications.

Publication dates define groups. This design does not test prediction of future publications. Its strongest interpretation concerns a frozen external memory rule on one additional technical publisher. It leaves open whether a decoder learns the same rule internally or improves during pretraining.
