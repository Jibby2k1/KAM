# A counters-only FEVEROUS fact-evidence source check

The source stage uses the versioned representation at the author-hosted experimental validation URL. It records the original length, ETag, Last-Modified and full body SHA-256 and accepts a single direct GET. The original Zenodo v1 object has different size. No article dump, train or blind test file is requested or decoded. The model remains outside the study.

Each original single-page evidence alternative defines a candidate support set. Between two claims on the same page, the selected-alternative test compares one complete recorded support set per endpoint. A conservative variant excludes positions in every other known evidence alternative of the rival. Two exclusive element positions are required on each side for the strong count. Page normalization and exact claim deduplication prevent an opportunity from multiplying across repeated IDs. Further rights, candidate-row and prior-exposure checks matter before an independent role is admitted. [Frozen source prospect](PROSPECTIVE_E622.md)

    shasum -a 256 -c E622_STAGE.sha256
    python3.11 -B fixture_e622.py | cmp - generated.safe.json

Run the two owner steps separately with private paths after the exact publisher transfer is authorized.

    python3.11 -B fetch_e622.py --stage-sha256 "$E622_STAGE" --output "$FRESH_OWNER_CAPTURE"
    python3.11 -B census_e622.py --stage-sha256 "$E622_STAGE" --input "$OWNER_CAPTURE" \
      --transport-sha256 "$EXACT_TRANSPORT" --output "$OWNER_AGGREGATE"

A successful report counts eligible validation geometry only. It releases no text, evidence ids, group assignments or predictions.
