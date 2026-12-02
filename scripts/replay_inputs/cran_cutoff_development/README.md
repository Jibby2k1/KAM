# CRAN retained-release development controls

E309 ran only on the original fixed development role. The 258-row native retained bank covered 32 package groups, while source qualification fixed 21 case pairs and 42 endpoint questions. The query names the exact package. Version spelling and publication observations are native. Display wording, row order, and the broad UTC bounds applied to recorded civil times are generated formatting. The source role, scored classes and answers stayed separate from reader-only ranking. No native held event payload, held query or label entered the stage.

| Full-bank control | Exact endpoints / 42 | Both cutoffs exact / 21 | Interval overlap abstentions |
|---|---:|---:|---:|
| Typed maximum eligible version, two independent implementations | 42 | 21 | 0 |
| Typed latest publication with exact package | 41 | 20 | 1 |
| Civil timestamp treated as UTC, descriptive only | 42 | 21 | 0 |
| Cutoff-blind maximum version | 6 | 0 | 0 |
| Scorer-only current version guess | 6 | 0 | 0 |
| Unfiltered whole-bank latest publication | 2 | 0 | 0 |

Source qualification already required uniquely determined cutoff answers. The two 42/42 full typed results check replay fidelity for that selected cohort. The only full typed latest-time error was abstention from overlapping admissible intervals. The unfiltered time control always answered and had no overlap abstentions. Correctness for the unfiltered control required both raw package and version; no wrong-package prediction got credit merely for using equal version text. The point-clock shortcut matched the full typed solver on these cutoffs. This does not identify the publisher's native timezone. Across each changed pair, a single cutoff-blind answer cannot recover both versions. Controlled stable cases have a higher version published after their second cutoff.

| Fixed 8-row ranking | Changed pair answer presence / 12 | Stable pair answer presence / 9 | Strict pairs / 21 | Both higher-competitor certificates visible / 21 |
|---|---:|---:|---:|---:|
| Global hash | 0 | 2 | 2 | 0 |
| Exact package name plus stable hash, descriptive | 9 | 9 | 18 | 17 |
| BM25 over display text | 5 | 7 | 12 | 11 |
| Typed package-and-cutoff ranking | 12 | 9 | 21 | 14 |

**The preregistered text-ranking gate failed.** BM25 found seven stable pairs, above the registered six-case floor, but its five changed pairs missed the required eight. The two baseline methods had six strict pair disagreements, all favoring exact package-name plus stable hash, giving a descriptive two-sided exact sign p-value of .03125 across the 21 fixed groups. The package-name-only comparator is effectively given the address. It answers a different practical question from learned semantic routing. Cross-package distractors are native, and BM25 placed 181 of them into its 336 combined eight-row lists versus 82 for name-plus-hash. No wrong-package item in those two primary lists had the exact raw answer version spelling.

The transparent typed ranker already implements package lookup and cutoff eligibility. It reached 21/21 paired exact answers at every tested budget though it exposed complete higher-rank comparison evidence for only 7, 14 and 19 pairs at k=4, 8 and 16. Correct answers from a truncated bank therefore cannot be treated as proofs that every higher contender was shown. BM25's 18/21 result at the secondary k=16 budget did not amend its registered k=8 gate. The stage did not open, score or select held cases and made no model comparison. [Official CRAN action source](https://svn.r-project.org/R/trunk/src/library/tools/R/CRANtools.R#L776)

## Replay

Use Python 3.11. Run the no-network generated checks and count-only verification below from this package. This package contains no native rows, question text, expected answers, private IDs, per-case scores or role authorization files.

```sh
shasum -a 256 -c PACKAGE.sha256
python3 -B fixture_e309.py | cmp - generated-execution-safe.json
python3 -B verify_safe_e309.py --source source-safe.json --ranks ranking-safe.json \
  --result native-e309-development-aggregate-safe.json | cmp - verification-safe.json
```

The exact native runner depends on separately authorized owner-local E299/E305/E307 source seals and pinned mutable publisher objects. The native ranker reads only the development reader. The final scorer independently executes the frozen ranker before its one separately sealed development answer join.
