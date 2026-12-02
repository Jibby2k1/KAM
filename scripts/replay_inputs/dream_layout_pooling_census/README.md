# E413 · How many forwards can pooling compatible DREAM layouts save?

Group only rows at the same width and archived numerical family. Pool all six simultaneously ready layouts for full scoring and only the first three mandatory layouts for staged scoring. Each later staged view still needs the previous stopping decision. The CPU census uses exact archived logits for those decisions. All **224** per-window, per-family and per-arm counts match the actual separate-layout E405 experiment before evaluating pooling.

| Physical B8 forwards per checkpoint | Separate layouts | Compatible pooled layouts | Change |
| --- | ---: | ---: | ---: |
| Full six-layout scoring | 1,656 | 1,546 | −110 (−6.64%) |
| Staged scoring, seven-reader range | 966–996 | 920–950 | −46 per reader |

The full comparator benefits more from pooling. Relative staged forward savings move from **39.86–41.67%** to **38.55–40.49%** as both arms improve. This is a count with fixed stopping actions, not a speed measurement or an exactness test after changing actual batch companions. The next GPU scout compares within the same runtime. No answer key was opened. [Pinned CPU census and all counts](census.safe.json) · [Frozen procedure](stage-v1/PROSPECTIVE_E413.md) · [Exact packing bound](../masked_layout_pooling_lean/README.md) · [Earlier physical schedule](../dream_mask_family_serving/README.md)
