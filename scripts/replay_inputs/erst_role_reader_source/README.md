# eRST private reader and marker geometry

The reader fixture replays the same 12 article-disjoint natural-order pairs admitted by the source audit. Its 24 native examples each appear with complementary role questions in both displayed candidate orders. The fixture yields 96 literal reader presentations. Reader rows contain only `id`, `question`, and the two literal native EDU `choices`. A physically separate scorer file supplies the expected zero-based `target_slot`, presentation layout, native source role, token positions and paired document structure. The documents and reader outputs remain local.

The v1 lexical-subtype check admitted zero masked presentations. Seven source items had no attached discourse marker. The 17 attached markers had `type=dm`, `subtype=dm`, and `status=gold`, and the generic `dm` subtype is explicitly declared in all 47 native source headers. It provides no independent lexical value. The v1 protocol and receipt preserve that decision.

A separately sealed coordinate-only check verified all 17 publisher gold markers against the native token sequence. It uses the authors' exact 1-based indexing over space-separated words in numeric EDU order. Every replacement is `[MASK]` at a published coordinate within the two admitted exact EDUs, leaving all other source words untouched. The 17 items produce 68 masked presentations. The edited token count is one for 15 items, two for one item, and six for one item. Seven unmarked source items also produce 28 identity rows unchanged from the literal reader. Original literal reader bytes and all scorekeeper geometry match v1. [Author annotation tool and token numbering](https://github.com/amir-zeldes/rstweb/blob/a0b3b8686516b720fe652fd8f1650802ac7d9cfa/structure.py#L234-L269), [pinned corpus data and annotation](https://github.com/amir-zeldes/gum/tree/1d999e5a0327ecb83015007774f6a9be23ecbc41).

| Relation | Complete opposite-native-order source pairs with masks |
| --- | ---: |
| Cause | 1 |
| Condition | 4 |
| Evidence | 0 |

An all-relation comparison of matched native-order pairs cannot use this mask subset. The displayed-slot complement and symmetry checks apply to all presentations, including masked items that lack a masked partner in the other natural order. Replacement markers can themselves convey a position cue. Literal and masked rows preserve the publisher word token count. No guarantee extends to another tokenizer or to semantic sufficiency of two isolated discourse units. The fixture includes no model fit or score.

The executable fixtures check positive and invalid marker coordinates, matching of source pins, complement targets, candidate exchange and equality of the no-marker identity subset. Independent source readback and a fresh run preserved all private artifact and safe-aggregate digests.
