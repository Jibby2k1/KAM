# WikiSQL source-only fallback for a single-fact intervention

The alternate source uses original WikiSQL development questions and complete publisher tables. It keeps each question, full table layout, filter cells, and two answer options fixed. One world changes the uniquely selected non-filter cell to a native value from the same column. A sham changes one different, nonselected cell in the same column using a third native value. The altered answer is a source-derived counterfactual. [Publisher archive and original source audit](../../wikisql_structured_source/RESULT.md)

The qualifier first checks the original table and program against the publisher SQLite member. It separately materializes all three grids into typed SQLite. SQLite and the exact executor from the prior WikiSQL source audit must select the same unique row, flip the answer only after the target edit, and agree on the answer value. Tables with unqualified predicates or ambiguous headers and rows are excluded. [Independent executor and source pins](../../wikisql_structured_source/qualify_e641.py)

Both choice orders use the pinned Llama tokenizer, the original question, the same title-free table serialization and the same option text. All six prompts have identical token counts. Each edit changes one nonempty contiguous token span of at most eight tokens. Target and sham spans are disjoint and have equal length. A private 256-bit key blinds both the displayed answer order and the order of the three worlds. The owner key records the expected A/B labels and physical token spans separately from the model wire. The model-facing wire supplies token IDs with an opaque case handle.

The prior audit reserves the full WTQ/SQUALL page and table inventory, the TabFact page catalog, the earlier FEVEROUS/TabVer table and claim carriers, the full 2Wiki development member including the 128 archived oracle questions, known earlier 2Wiki train cases joined to the pinned publisher bytes, and named HotpotQA, MuSiQue, and evidence-binding documents. It joins exact case, page, normalized title, normalized question, and full ordered or row-permuted inventory fingerprints wherever the prior source supplies them. The current source groups transitive aliases before slotting each whole component into one role and selects only one case per component. The qualification concerns the named exact reservations. Backbone pretraining and approximate matches are outside the observed scope. [Reservation projector](reservations.py)

The role sizes are 32 train, 12 development, and 48 held. These are source roles prepared independently of the earlier 2Wiki oracle decision. The projection qualifies cell lookup with some multi-condition questions. Most admitted questions use a single filter, so results here would describe structured lookup. Standalone prompt widths vary. A later fixed-8K model study would need a separately sealed layout and a physical route check for the target and sham spans. No model was fit or scored during qualification.

## Qualification result

All three roles reached their requested sizes, with 92 separate components. The exact prior-source joins excluded 1,009 of 2,387 component groups and resolved all 128 archived 2Wiki oracle groups. Across the held role, each target and sham edit changes one to eight tokens. The standalone prompts span 190 to 3,751 tokens. Forty held cases place the two edits in different 64-token blocks at this layout, and 46 place each individual edit within a single block. A heuristic picking the more frequent option in the selected column could recover both factual and changed answers on three of the 48 held pairs. This is a source diagnostic computed from values. [Safe aggregate receipt](qualification.safe.json)

## Owner replay

Use Python 3.11, `tokenizers==0.22.2`, PyArrow, the exact E641 development archive and the pinned Llama tokenizer. Begin in a real empty mode-0700 directory under the owner account. Store a 32-byte private order key at mode 0600 outside that directory. Use the same key to reproduce the exact wires and score keys. The qualifier writes the six role files only after all three floors pass. All owner outputs use mode 0600. Publish only the qualification receipt.

```sh
python3.11 -B fixture.py "$TOKENIZER"
python3.11 -B qualify.py --archive "$WIKISQL" --tokenizer "$TOKENIZER" \
  --out "$OWNER_OUTPUT" --blind-key "$OWNER_ORDER_KEY" \
  --reserve-wtq "$WTQ" --reserve-tabfact "$TABFACT_PAGE_CATALOG" \
  --reserve-tabver "$TABVER_DEV" --reserve-tabver "$TABVER_TRAIN" \
  --reserve-oracle-parent "$ARCHIVED_ORACLE_MANIFEST" \
  --reserve-twowiki-dev "$TWOWIKI_DEV" --reserve-twowiki-train "$TWOWIKI_TRAIN" \
  --reserve "$EARLIER_RESERVATION"
python3.11 -B verify.py "$OWNER_OUTPUT/qualification.safe.json" --private-root "$OWNER_OUTPUT"
```

Repeat `--reserve` for every earlier artifact in the run. The safe receipt records the exact input digests, aggregate role counts, edit and token bounds, and output commitments. The generated fixture checks exact SQLite answers, role label flips, mirrored equal token lengths, edit sizes, and row-permuted table duplicate detection.
