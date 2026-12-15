# What does it mean to compare the same token mix?

Suppose the first collection has 90 occurrences of a token and the second has 30. Give each first-collection example weight ⅓ and each second-collection example weight 1. Both contribute mass 30. A token seen only on one side receives zero. In general, for counts a and b, use m = min(a,b) and weights m/a and m/b on observed examples. This maximizes shared mass if no occurrence can have weight above one and each cell has to balance.

Now suppose a second token occurs 10 and 70 times. The raw collections each have 100 examples with very different proportions. Each matched collection has effective mass 40, with the same 75% and 25% proportions. All observations from shared cells contribute, so this is a weight sum, not the number of unique examples or independent observations.

Denote by fᵢ and gᵢ the two mean branch effects in cell i. The matched gap is

    Σᵢ mᵢ (fᵢ − gᵢ) / Σᵢ mᵢ.

Adding any common cell effect to both sides leaves this unchanged. So a nonzero gap cannot arise purely from different relative frequencies of these cells. But finer features, such as which word appeared two positions earlier, can still differ inside a cell. Excluded cells tell us nothing about the effect on the retained examples. Drawing conclusions about source causation would require a separate intervention.

[Lean proof](Overlap.lean) · [Axiom audit](Overlap.log). The four statements verify maximality under cellwise bounds, exact mass including empty cells with Lean's totalized division, balance of arbitrary cell features and cancellation of shared effects. The numerical code divides only for observed samples. The proof does not validate the choice of categories or sampling assumptions.
