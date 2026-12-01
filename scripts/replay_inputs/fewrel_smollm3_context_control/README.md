# FewRel sentence and candidate-name control

On 72 fresh FewRel pairs, frozen SmolLM3-3B recovered **37/72** with the intact sentence, **24/72** with the two marked names anonymized, and **43/72** with the original marked names and relation question alone. This last arm retains the markers and candidate order. Each pair contains two separately scored sentences with opposite annotated mention order. The endpoint requires a positive gold-aligned margin, averaged over the four role and layout views, for both sentences. [Exact protocol](protocol.json) · [Aggregate results](receipts/aggregate.json)

The registered primary contrast, intact minus names-only, was **−8.33 percentage points** with a paired 95% interval of **[−22.22, +5.56]**. The intact arm passed its 40% capability floor, but the primary contrast did not meet the registered criterion for incremental context use. Anonymized minus intact was **−18.06 points [−30.56, −5.56]**. It met the marked-name dependence criterion and missed the anonymization retention criterion. The intervals condition on the three fixed families, creation, institution, and place.

The intervention changed the marked strings, prompt length, and potentially grammatical cues or calibration. Surrounding text can also carry identity cues. The names-only outcome shows how far marked names, relation wording, and order cues suffice together on this panel. The comparison leaves the source of that signal unresolved.

## Verify on CPU

The public verifier needs Python 3.11 and its standard library. It checks exact code and protocol bytes, the pinned prior selections, the input and score seal chain, and the aggregate decisions.

~~~sh
python3.11 -B verify_public.py
~~~

For sealed-score readback, use Python 3.11 and NumPy with the exact materialized author training split and the authorized original private scoring directory. That directory contains the blind panel, input seal, private score rows, token replay seal, and score seal. The wrapper verifies those byte commitments before opening labels, recomputes the aggregate in temporary private scratch, and compares its bytes to the original aggregate. It keeps the original scoring directory read-only.

~~~sh
python3.11 -B replay.py grade --source "$READER_SPLITS" --work "$SEALED_SCORES"
~~~

For blind selection replay, use the same split and the pinned tokenizer files in an external model directory with the exact `verified-assets.json` in its parent. CPU selection uses Transformers 5.14.0, Tokenizers 0.22.2, and Jinja2 3.1.6. It checks the blind panel and nine ordered commitments spanning the user text, full chat text, and token IDs for each arm. [Original CPU admission](receipts/cpu-admission-receipt.json) · [Tokenizer and split commitments](receipts/input-seal.json) · [Frozen model assets](../fewrel_smollm3_role_replication/verified-assets.json)

~~~sh
python3.11 -B replay.py select --source "$READER_SPLITS" --model "$LOCAL_TOKENIZER" \
  --prior-root "$PRIOR_ROOT" --work "$FRESH_PRIVATE_SELECTION"
~~~

The prior root follows the historical layout below. Each directory contains the corresponding blind data and its selection seal. Keep the split, tokenizer, prior panels, and score rows in external private storage.

~~~text
native_prefix_reader/native-v1/
native_prefix_reader/prompt_role_repair/fresh-v1/
native_prefix_reader/prompt_role_repair/fresh-v2/
smollm3_model_preflight/two_view_policy/frozen-v1/
smollm3_model_preflight/two_view_policy/frozen-v2/
smollm3_model_preflight/two_view_policy/timing-v1/
~~~

Rebuild the exact source split from the [FewRel materializer recipe](../fewrel_role_transfer/README.md#reproduce). For fresh prior-panel reconstruction, set `PACKAGE` to this package's absolute path, use a fresh external private directory for `PRIOR_ROOT`, and run the predecessor selection tools before the context-control selection. These predecessor commands rebuild their own selections separately from the context-control phase.

~~~sh
umask 077
base="$PACKAGE/.."
native="$PRIOR_ROOT/native_prefix_reader"
repair="$native/prompt_role_repair"
adaptive="$PRIOR_ROOT/smollm3_model_preflight/two_view_policy"
mkdir -p "$repair/fresh-v1" "$adaptive/frozen-v1"

python3.11 -B "$base/fewrel_native_prefix/native.py" prepare \
  --source "$READER_SPLITS" --work "$native/native-v1"
python3.11 -B "$base/fewrel_smollm3_role_replication/replay.py" select \
  --splits "$READER_SPLITS" --output "$repair/fresh-v2"
cp "$repair/fresh-v2/blind-natural.json" "$repair/fresh-v1/"
cp "$base/fewrel_native_two_view/receipts/prior-explicit-v1-seal.json" \
  "$repair/fresh-v1/input-seal.json"

python3.11 -B "$base/fewrel_native_two_view/replay.py" select \
  --source "$READER_SPLITS" --work "$adaptive/frozen-v2" --timing "$adaptive/timing-v1"
cp "$adaptive/frozen-v2/blind-calibration.json" "$adaptive/frozen-v2/blind-test.json" \
  "$adaptive/frozen-v1/"
cp "$PACKAGE/receipts/prior-adaptive-v1-seal.json" "$adaptive/frozen-v1/input-seal.json"
~~~

The frozen v1 and v2 blind files match within each of the wording and adaptive comparisons. Their seals preserve the distinct protocol histories. The CPU wrapper exposes selection and grading. The retained scorer records the original model stage for provenance. [Execution lock](execution-lock.json) · [Token replay seal](receipts/token-replay-seal.json) · [Score seal](receipts/score-seal.json)
