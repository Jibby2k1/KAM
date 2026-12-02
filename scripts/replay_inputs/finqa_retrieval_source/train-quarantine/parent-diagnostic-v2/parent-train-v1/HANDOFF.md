# FinQA independent train-source admission

Run from this directory with Python 3.11 or newer.

    shasum -a 256 --check FINQA_TRAIN_STAGE.sha256
    PYTHONDONTWRITEBYTECODE=1 python3.11 fixture_finqa_train.py

After owning the independently authorized exact author train object, run:

    PYTHONDONTWRITEBYTECODE=1 python3.11 project_finqa_train.py --dev-projection /absolute/canonical/finqa-owner-dev-v1/projection-v1 --train-input /absolute/canonical/private-train.json --train-capture-sha256 TRAIN_CAPTURE_SHA256 --output /absolute/canonical/fresh-train-projection

The frozen dev safe pin is b831f786c0a5be0c17d6e93a60bc0a9481c101beef96151e502130129702e873. Mode 0700 is required for its projection and owner-private folders. The only content files read from dev are the committed blind wire and group index. The train source must be a regular owner file of mode 0600 and hash to both the absolute author Git object identity and the owner capture SHA-256. The destination is a fresh owner directory. A structurally authenticated stop produces only source.safe.json with exit code 2. An unauthenticated input refuses before output.

The verified train projection writes an owner-private ledger for all train ordinals, fit and tuning blind wires, and separate fit and tuning support sidecars. Local role ordinals run from zero in source order. The support sidecars contain only the selected local support ordinals. Original training programs and execution answers stay in the pinned source. Dev evaluation artifacts are only read and their contents are never copied into the train projection.

source.safe.json contains only counts, scope flags and digests. It includes direct cross-object report, inventory, normalized-question and company overlap counts, transitive graph exclusions, the report/inventory-only exclusion sensitivity, and verified zero remaining overlap under all registered edges between the fitting, tuning and development roles. Company overlap is a separately counted sensitivity and does not split a report. This source stage does not train, score or prepare any remote submission.
