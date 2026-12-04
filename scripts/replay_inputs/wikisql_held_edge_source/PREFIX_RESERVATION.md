# Reserve the original WikiSQL held search prefix

Use this helper only after the registered development search nominates a band. Pass the frozen development owner's aggregate receipt and its independently recorded SHA-256. The helper stops before reading any publisher data if that receipt lacks a passing nominee.

The original publisher-test qualifier walked connected families in the order defined by `qualify_held.ordering("family", root)`. It counted each visited family once, accepted at most one case per family, and stopped at its 48th acceptance. Its published capacity receipt records 123 visited families. Reserving all 123 covers the 48 accepted families and the other 75 it inspected. The helper reconstructs that walk from the original archive, transport, code and historical inventory pins. It reads source identities in temporary owner custody and never runs source qualification, model scoring, answer grading or a new candidate draw. It needs neither the former answer key nor the former option-order key.

Make an empty mode-0700 owner directory. Call `reserve_held_prefix.py` with `--out`, `--archive`, `--development-receipt` and `--development-receipt-sha256`. Pass every original historical source argument from the first qualification command, including all repeated `--reserve-tabver` and `--reserve` arguments. The original source environment provides the inherited Python dependencies. The helper checks exact historical inputs, archive/member seals, family population and prior match reasons. The original tokenizer and old blind key are unnecessary for this source identity replay.

On success the output contains a directory named `prefix-reservation` with two files. Preserve the printed manifest SHA independently.

- `prefix-reservation.safe.json` contains counts and provenance digests only. Its 2,289 untouched components count is relative to the 2,412 eligible original family identities and precedes any supplemental reservations or fresh source qualification.
- `prefix-reservation.private.json` contains the canonical old roots and every test table identity in each reserved component. Keep it owner-only. It contains no cases, text, model inputs or answer labels.

The future source qualifier should verify the capsule through `load_reserved_members(bundle, manifest_pin)`. After forming the final transitive identity closure, exclude every entire component intersecting those authenticated member tables. This preserves the exclusion if a supplemental join changes a family's canonical root. Keep any other prior publisher-test families in independently authenticated reservations and apply the union before any subsequent selection. Then verify empty overlap and qualify on the final eligible pool under the prospect's frozen layout and source rules. The original source driver remains frozen and only accepts its original historical reservation inventory.

`python fixture_reserve_held_prefix.py` exercises the original qualifier's loop on invented data. It verifies coverage of two different 48-family selections and rejects nominee, count, order and commitment drift. Its sole actual input is the public original aggregate capacity receipt.
