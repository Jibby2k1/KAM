# A real two-cue interaction can be outweighed by simpler score effects

In the sealed invented-language pilot, the two-cue interaction has the correct sign in **all 24 families**, in either answer order, both with and without nuisance. Yet the original reader solved **0/24** families in both orders independently. After averaging the two aligned margins it solves **8/24**. In that replay, subtracting the family response offset alone drops the count to **2/24**. Subtracting both single-cue terms along with the offset gives **24/24**. [Frozen diagnostic](MARGIN_DIAGNOSTIC_PROSPECT.md) · [Safe aggregate](margin-diagnostic.safe.json) · [Exact threshold in Lean](../../../docs/research/QUARTET_MARGIN.md)

| Full-evidence decode | Observed strict families | Subtract family offset | Keep only the mixed term |
| --- | ---: | ---: | ---: |
| Ordinary option order | 7/24 | 3/24 | 24/24 |
| Aligned reversed order | 0/24 | 1/24 | 24/24 |
| Average of the aligned orders | 8/24 | 2/24 | 24/24 |
| Average with nuisance sentence | 8/24 | 4/24 | 24/24 |

Each row requires all four views correct for its own decoding method. The original competence criterion instead requires every view to be correct independently in both orders. The frozen decision remains a miss. The two-pass mean has a mean signed interaction of **+2.475 logits** and a mean threshold of **2.829 logits**. Removing just the offset loses six families and gains zero in that decode. Removing the offset and both simpler cue terms gains 16 families and loses zero. Both one-cue arms have exactly zero mixed term for every family and decode.

This is a forensic use of all four scores and their known cue indices. The remainder is the alternating component by construction. Its positive sign shows that the jointly varied cues move scores in the correct pattern on this panel. The subtraction requires seeing the complete quartet and supplies no measured held or single-example improvement. HPG CPU job `54085338` authenticated the original wire, raw score file, owner key and safe grade. Its exact binary score replay reproduced all original accuracy counts, ties and averaged interactions. [Original pilot](RESULTS.md) · [Analyzer and generated arithmetic checks](diagnose_margin.py)
