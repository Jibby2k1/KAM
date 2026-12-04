# Natural Questions upstream development reducer

Use `development_gate.py` with an already authenticated owner roster, score arrays and article-level physical decisions. The reducer reads no files, emits no article identities or score rows, and returns only in-memory aggregate dictionaries. Establish donor-index parity, identical target vectors and exact restoration outside this statistics module.

- `source_gate(article_ids, width_band)` gives the source decision and counts by width.
- `geometry_gate(article_ids, width_band, physical)` gives the physical decision and counts by width. Check this before opening continuation scores.
- `stock_gate(mean, article_ids, width_band, *, first=None, summed=None, answer_tokens=None)` gives the stock decision and teacher-forced summaries.
- `matched_gate(mean, physical, article_ids, width_band, *, first=None, summed=None, answer_tokens=None)` grades the continuation tape after the owner admits stock and physical gates.

The axes are article, fit, arm, age and world. Use the original fit order 731201, 731211, 731221; top-four linear then SiLU; update 64 then 256. Stock world order is intact, removed, sham. Patched world order is removed donor, sham donor. Article IDs are unique opaque integer ordinals or nonempty strings in one common type. Width codes 0 and 1 represent the registered 2K-4K and 4K-8K bands. Every source article has one Boolean physical decision for the full set of 12 states. For continuation arrays, all worlds at every state must be finite for admitted articles and NaN for unavailable articles. The all-eligible analysis inserts zero **effects**, retaining the original denominator. Optional first and summed scores use the same axes and masks. Supply verified article target lengths to enable summed scores.

Use `passed` and `checks` for decisions. The stock primary summary is `measures.mean.sham_minus_removed`; the matched primary is `measures.mean.admitted_sham_minus_removed_donor`. Both offer `all`, `by_fit` and `by_arm_age`. The matched summary also provides `descriptive_late_interaction`. The zero-imputed scope is under `measures.mean.all_eligible_unavailable_zero` and is descriptive. Both phases use NumPy PCG64 seed 901249 and 20,000 two-sided whole-article percentile draws. Each cohort shares the same draws across signed worlds, states and score measures.

The only dependency is NumPy. Run the invented fixtures with `python -B fixture_development_gate.py`.
