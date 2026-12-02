# FinQA source-only owner stage

Run the generated fixture from this directory with Python 3.11 or later.

    PYTHONDONTWRITEBYTECODE=1 python3.11 fixture_finqa_dev.py

Verify the frozen stage.

    shasum -a 256 --check FINQA_SOURCE_STAGE.sha256

After separate owner authorization and capture, run the offline projector.

    PYTHONDONTWRITEBYTECODE=1 python3.11 admit_finqa_dev.py --input /absolute/private/dev.json --source-sha256 SHA256_FROM_OWNER_CAPTURE --output /absolute/private/fresh-dev-projection

Use a regular owner-held source file with mode 0600 and canonical absolute, symlink-free parent path. The stage requires the registered 10,954,658 source bytes, Git blob SHA-1 and owner capture SHA-256. The output directory must be fresh. Exit 2 after a structurally authenticated corpus stop means the output contains only source.safe.json. Failed source authentication prevents output.

On a passing structural source census, source.safe.json contains counts and commitments only. The four private artifacts are separate files and mode 0600. Blind wire uses all 883 source ordinals, unchanged question text and typed document units only. A separate address file supports the prospective matched intervention schedule. The grade file contains gold and is restricted. The group index preserves source joins and independence audit facts. Candidate rendering and candidate selection do not consume gold. A structurally eligible twin subset occurs only in the restricted address file and does not change which rows appear in the blind wire, group index or grade file.

The stage estimates within-dev structural pairing using a stable disjoint greedy match and at most two pairs per report component. It has no train-body input and makes no cross-object train/dev overlap claim. Tokenized sham geometry, operand binding, study approval and reader scoring are outside this source-only stage. Legacy retrieved-candidate fields are ignored. Typed originals preserve duplicate units, empty cells and missing columns. A nonempty extra cell unable to appear in the author renderer stops the projection instead of truncating data or selecting rows.

The synthetic replay verifies 28 candidate ordinal occurrences across four complete rows, byte-identical blind output under label mutation, independent header/row serialization, typed support checks, duplicate and missing IDs, ownership and source-pin failures, and safe-only failure output. The package was tested with generated inputs.
