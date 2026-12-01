# MuLMS directed role source census

MuLMS passed the mixed-entity-type source gate on the author training split. The 7,538 sentences come from 36 articles with distinct ordered normalized sentence sequences. After the exact direction, span, and duplicate checks, 9,526 eligible annotations remained. A joint witness contains 12 naturally opposite mention-order pairs across seven relation labels and 24 distinct articles. The same relation and ordered endpoint type signature are fixed within each pair. The three registered groups supply four pairs each.

| Relation family | Mixed-type witness pairs | Relation labels represented | Equal-type witness pairs in the maximum assembly |
| --- | ---: | ---: | ---: |
| Material use or form | 4 | 2 | 16 |
| Observed property | 4 | 2 | 0 |
| Measurement setup | 4 | 3 | 0 |

The equal-entity-type joint gate failed. Every same-type opposite-order pair comes from the material family under the frozen filters. The exact optimizer maximum was 16 pairs across 32 articles. That assembly used 15 `usedAs` pairs and one `hasForm` pair. Type identification can still resolve roles in part of the mixed-type panel. The article is the independent source unit. An exact wording check covers strings and repeated documents. Scientific entity alias equivalence and common topical sources remain possible.

Before the census, the author card reported inner folds as `tune1` through `tune5`. A metadata-only check found physical names `train1` through `train5` inside the SHA-pinned download. The compatibility receipt records this naming discrepancy and retains the fixed relation labels, geometry, matching gates, and publisher split. The author validation and test objects remained sealed throughout. This release contains aggregate feasibility counts and executable checks. No reader was trained or evaluated.

## Reproduce

From this directory, use Python 3.11 with NumPy 2.4.6, SciPy 1.17.1, and PyArrow 20.0.0. The SHA-verified training member is licensed CC BY-SA 4.0. MuLMS was created by Timo Pierre Schrader, Matteo Finco, Stefan Grünewald, Felix Hildebrand, and Annemarie Friedrich. The source paper records CC BY licensing for the underlying articles. [MuLMS paper and attribution](https://aclanthology.org/2023.wiesp-1.11/), [pinned author release](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS/tree/bc1c97d63b194e1102ff2e80f1b1bd7379148d6a), [corpus license](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS/blob/bc1c97d63b194e1102ff2e80f1b1bd7379148d6a/LICENSE_CORPUS).

```sh
python -B fetch_pinned_train.py private/train-00000-of-00001.parquet
python -B audit.py --self-test
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -B audit.py --train private/train-00000-of-00001.parquet --out private/replay.json
cmp aggregate.json private/replay.json
```

Archive SHA-256 commitments are recorded here by file.

```text
protocol.json                  da2dbc2aefe80ba6e070d71b858f285f822f846933fc586e9e00efaf1125cdae
metadata-compatibility.json     385afbe51147ae481ba14e6de7f18b29fb5032abe27aa1a9741f6092990b274d
audit.py                       e8f82e81d9f1883bb3fec6af89d25fadb416312803185f56bbbbfad659306899
fetch_pinned_train.py          9e6534edc980cde4c3bd4b737dc137a4c1b1db68ff01aa032dcaba4ec36d74d8
aggregate.json                 7b75b37f48b154762a0c0fc24c111f55f8280ed238af557a0fd5ad20961694b2
```
