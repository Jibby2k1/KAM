# Social IQa source-only handoff

The author release is selected over the converted parquet to preserve publisher row order and keep the answer key semantically separate. The plan evaluates all 1,954 public validation items with the existing untouched Llama and three frozen KAM/dot pairs. Coreference exposure and the earlier E252 transfer boundary are recorded in SOURCE_TRACE.md. [Ai2 publisher object checksum](https://huggingface.co/datasets/allenai/social_i_qa/blob/54e4776dd86d0a52f6a96b034456107cbe8cad1f/dataset_infos.json)

Check the package and run its in-memory fixtures with standard Python.

```sh
shasum -a 256 -c STAGE.sha256
python3 -B fixture_source_boundary.py
```

Only synthetic archives and rows are constructed by these tests. source_boundary.py is a pure library preflight preserving the full row denominator after strict source authentication. It contains no downloader, native-file CLI or label decoder. A separate owner review would arm the exact publisher source before any real data opens. Archive authorization would transport bundled compressed train and key bytes, so choose this route only if that owner-local boundary is appropriate. A separated statistical grader, fixed letter/token geometry and a measured inference timing gate still need preparation. Neither a benchmark result nor source eligibility was measured here.
