# Owner-local E665 replay

The prospect and lock fix an exploratory native comparison on the exact closed E658 development source. E658 and E660 stay closed. This stage adds three separate owner-local invocations and no runtime download. A source-only archive contains the frozen E658 dependency and generated tests. It has no model weights or native data.

Use the owner-verified six-file model directory. The ranker independently verifies all six bytes and publisher hashes before loading locally. This stage uses Python 3.11, Torch 2.10.0, Transformers 5.14.0, tokenizers 0.22.2 and safetensors 0.8.0. NumPy is required by the owner grader. The existing local Python and dependency path can be selected as below. No package installation or external request occurs in any phase. Keep inputs and outputs owner-local. [Pinned model assets](https://huggingface.co/intfloat/multilingual-e5-small/tree/fd1525a9fd15316a2d503bf26ab031a61d056e98)

```sh
export PYTHONPATH=/private/tmp/kam-dec01/drop-scalar-benchmark-prospective/pydeps
E665_PY=/Users/jibby2k1/micromamba/envs/neurobench-caiman-1.13.1/bin/python3.11
E665_SRC=/private/tmp/kam-dec03/imtqa_attachment_dev_e665
E665_OWNER=/private/tmp/kam-dec03/imtqa-attachment-owner-e665-v1
E665_INPUT=/private/tmp/kam-dec03/imtqa-role-owner-e658-v1
E665_STAGE=<verified-stage-sha256>

"$E665_PY" -B "$E665_SRC/run_e665.py" --stage-sha256 "$E665_STAGE" project \
  --owner-dev "$E665_INPUT" --output "$E665_OWNER/projection-v1"

"$E665_PY" -B "$E665_SRC/run_e665.py" --stage-sha256 "$E665_STAGE" score \
  --worker "$E665_OWNER/projection-v1/worker" --blind-sha256 "$E665_BLIND_SHA" \
  --assets "$E665_OWNER/e5" --output "$E665_OWNER/scores-v1"

"$E665_PY" -B "$E665_SRC/run_e665.py" --stage-sha256 "$E665_STAGE" grade \
  --worker "$E665_OWNER/projection-v1/worker" --blind-sha256 "$E665_BLIND_SHA" \
  --scores "$E665_OWNER/scores-v1" --score-sha256 "$E665_SCORE_SHA" \
  --owner-key "$E665_OWNER/projection-v1/owner" --owner-key-sha256 "$E665_KEY_SHA" \
  --output "$E665_OWNER/grade-v1"
```

Use the returned blind and owner-key receipt SHA-256 values from the first phase, and separately pin the score receipt SHA-256 after the second. The grade reads both authenticated scorer arrays and exact duplicate-input controls before any owner key. Raw text and per-case numeric output stay owner-local. The result is `grade-v1/grade.safe.json`. A movement failure retains complete exploratory estimates and prevents a positive decision.

Verify source and rerun the generated-only fixture before native projection.

```sh
shasum -a 256 -c E665_STAGE.sha256
(cd parents/e658-v2 && shasum -a 256 -c E658_STAGE.sha256)
"$E665_PY" -B fixture_e665.py --emit /private/tmp/e665-generated-replay.safe.json
cmp fixture.safe.json /private/tmp/e665-generated-replay.safe.json
```
