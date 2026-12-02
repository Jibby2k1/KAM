# FinQA bounded whole-component quarantine handoff

Run the generated-only replay and verify all source pins from this directory.

    PYTHONDONTWRITEBYTECODE=1 python3.11 fixture_quarantine_v3.py
    shasum -a 256 --check FINQA_QUARANTINE_STAGE.sha256

The offline owner run uses immutable already-captured objects and count-only predecessor receipts.

    PYTHONDONTWRITEBYTECODE=1 python3.11 project_finqa_train_v3.py --dev-projection /absolute/canonical/dev-projection --train-input /absolute/canonical/train.json --train-capture-sha256 49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6 --diagnosis /absolute/canonical/diagnostic-v2.safe.json --syntax /absolute/canonical/diagnostic-syntax-v2.safe.json --output /absolute/canonical/new-projection-v3

Every original training ordinal remains in the local census ledger. Retained fit and tuning wires use the frozen neutral serializer, with separate compact owner support keys. The malformed entry is excluded without repair, along with its entire connected component. Development data are authenticated and only its existing blind/index artifacts are read. No development gold, prediction file, model or remote service is used.

The source.safe.json receipt carries only counts, hashes and explicit custody flags. Successful native stage outputs remain private with mode 0600 and directory mode 0700. A repair-gate stop writes only a safe receipt and exits 2.
