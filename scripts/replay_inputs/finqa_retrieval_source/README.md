# FinQA native retrieval source qualification

The full 883-question official development panel from corrected author commit `0f16e2867befa6840783e58be38c9efb9229d742` qualifies. The independent source walkers reconcile 26,834 ordered candidates across 299 pages and 224 report components. There are 31 questions whose complete support exceeds a three-candidate budget. Duplicate candidate surfaces retain separate positions. A structural pairing census yields 123 disjoint twins spanning 99 components. Token-shape matching and safe joint operand edits require separate qualification. [Development projection method](HANDOFF.md) · [Aggregate source receipt](dev-source.safe.json)

The initial training projection stopped on one support-map entry. A count-only stage localized its signed-index shape. The registered repair quarantines its entire 13-question connected component, without replacing any support ID. Another 2,768 training questions are excluded through report or candidate/question overlap. Of 6,251 original training questions, 3,021 enter fit and 449 enter internal tuning. Exact pages are split-disjoint. The broader company/year and normalized-question grouping imposes an extra separation rule and removes all remaining registered cross-role edges. The complete development panel is unchanged. [Train quarantine method](train-quarantine/HANDOFF.md) · [Aggregate role audit](train-source.safe.json)

This release contains source code, generated fixtures and aggregate receipts. The native data, joins and grading keys remain in private research custody. No learned retrieval or answer result enters this source checkpoint. [Preregistered native comparison](FINQA_PROSPECT.md)

Run the development fixture from this directory and the training fixture from `train-quarantine` with Python 3.11. Both use generated rows.

    python3.11 -B fixture_finqa_dev.py
    cd train-quarantine
    python3.11 -B fixture_quarantine_v3.py
