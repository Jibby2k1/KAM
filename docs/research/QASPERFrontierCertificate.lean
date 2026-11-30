/-!
Replayed QASPER test points from the signed GPU receipts. Costs are sums of
represented binary64 F1 values multiplied by 144115188075855872.
Each pair stores a recovery count and the cheapest deterministic cost at that count.
Reproduce with scripts/analyze_kam_abstention_frontier.py.
-/

namespace KAM.QASPERFrontierCertificate

def points : List (Nat × Nat) :=
  [(0, 0),
   (1, 146299540672572383),
   (2, 419697008577880251),
   (4, 568101339155993731),
   (5, 1264465433820848505),
   (6, 1651236109511606981),
   (7, 2221469970368126871),
   (8, 2481013655139910659),
   (11, 2783472095997845323),
   (12, 2826541002779135579),
   (13, 2845397195611490551),
   (14, 3016219444334737183),
   (15, 3504752775341879551),
   (16, 3704392862719688551),
   (17, 3704392862719688551),
   (18, 4045665054735857223),
   (19, 4045665054735857223),
   (20, 4367671415137465911),
   (21, 5535424134163597905),
   (22, 6074976499074393445),
   (23, 6586083798143270560),
   (24, 6855633109067433816),
   (25, 7440319985201502962),
   (27, 7762177238570914410),
   (28, 7762177238570914410),
   (29, 8108238453014604206),
   (30, 8303352909279229942),
   (31, 8428700850640885790),
   (32, 8653831578698379876),
   (33, 8973846758235242780),
   (34, 9427930909755060692),
   (35, 9578938563347587932),
   (36, 9578938563347587932),
   (37, 10664650641662712428),
   (38, 11714563320896041832),
   (39, 11734790013959319848),
   (40, 12083010922946435713),
   (41, 13978457102436735325),
   (42, 14042188041163613811)]

theorem critical_count_rounding : 20 * (6 - 1 : Nat) < 102 ∧
    102 ≤ 20 * (6 : Nat) := by decide

theorem deterministic_minimum_on_points :
    (points.filter (fun p => decide (6 ≤ p.1))).all
      (fun p => decide (1651236109511606981 ≤ p.2)) = true := by decide

theorem deterministic_minimum_attained : (6, 1651236109511606981) ∈ points := by decide

theorem deterministic_two_point_budget_insufficient :
    (144115188075855872 : Nat) * 378 < 50 * 1651236109511606981 := by decide

theorem mixture_supporting_line_on_points :
    points.all (fun p => decide (15 * p.2 + 3477563715579863492 * 4 ≥ 15 * 568101339155993731 + 3477563715579863492 * p.1)) = true := by decide

theorem mixture_anchors_present : (4, 568101339155993731) ∈ points ∧ (19, 4045665054735857223) ∈ points := by decide

theorem mixture_attains_expected_target :
    20 * (139 * 4 + 11 * 19 : Nat) = 150 * 102 := by decide

theorem mixture_within_two_point_budget :
    50 * (139 * 568101339155993731 + 11 * 4045665054735857223 : Nat) ≤ 150 * 144115188075855872 * 378 := by decide

end KAM.QASPERFrontierCertificate
