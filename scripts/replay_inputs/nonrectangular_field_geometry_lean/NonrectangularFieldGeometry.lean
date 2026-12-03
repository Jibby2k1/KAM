import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Prod
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.NonrectangularFieldGeometry

variable {Row Col : Type*} [Fintype Row] [Fintype Col] [DecidableEq Row] [DecidableEq Col]

abbrev Bank (Row Col : Type*) := Finset (Row × Col)

def activeRows (s : Bank Row Col) : Finset Row := s.image Prod.fst

def activeCols (s : Bank Row Col) : Finset Col := s.image Prod.snd

omit [Fintype Row] [Fintype Col] [DecidableEq Col] in
private theorem row_active {s : Bank Row Col} {i : Row} {j : Col} (h : (i, j) ∈ s) :
    i ∈ activeRows s :=
  Finset.mem_image.mpr ⟨(i, j), h, rfl⟩

omit [Fintype Row] [Fintype Col] [DecidableEq Row] in
private theorem col_active {s : Bank Row Col} {i : Row} {j : Col} (h : (i, j) ∈ s) :
    j ∈ activeCols s :=
  Finset.mem_image.mpr ⟨(i, j), h, rfl⟩

noncomputable def weight (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ) (i : Row) (j : Col) : ℝ :=
  if (i, j) ∈ s then a i * b j else 0

noncomputable def partition (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ) : ℝ :=
  ∑ i, ∑ j, weight s a b i j

noncomputable def rowMass (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ) (i : Row) : ℝ :=
  ∑ j, weight s a b i j

noncomputable def colMass (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ) (j : Col) : ℝ :=
  ∑ i, weight s a b i j

noncomputable def joint (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ) (i : Row) (j : Col) : ℝ :=
  weight s a b i j / partition s a b

noncomputable def rowProb (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ) (i : Row) : ℝ :=
  rowMass s a b i / partition s a b

noncomputable def colProb (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ) (j : Col) : ℝ :=
  colMass s a b j / partition s a b

noncomputable def indicatorCovariance (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ)
    (i : Row) (j : Col) : ℝ := joint s a b i j - rowProb s a b i * colProb s a b j

omit [Fintype Row] [Fintype Col] in
private theorem weight_nonneg {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (i : Row) (j : Col) : 0 ≤ weight s a b i j := by
  unfold weight
  split_ifs
  · exact le_of_lt (mul_pos (ha i) (hb j))
  · exact le_rfl

omit [Fintype Row] in
private theorem rowMass_pos {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) {i : Row}
    (active : i ∈ activeRows s) : 0 < rowMass s a b i := by
  obtain ⟨⟨r, j⟩, cell, equal⟩ := Finset.mem_image.mp active
  change r = i at equal
  subst r
  apply Finset.sum_pos' (fun j _ => weight_nonneg ha hb i j)
  exact ⟨j, Finset.mem_univ _, by simpa [weight, cell] using mul_pos (ha i) (hb j)⟩

omit [Fintype Col] in
private theorem colMass_pos {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) {j : Col}
    (active : j ∈ activeCols s) : 0 < colMass s a b j := by
  obtain ⟨⟨i, c⟩, cell, equal⟩ := Finset.mem_image.mp active
  change c = j at equal
  subst c
  apply Finset.sum_pos' (fun i _ => weight_nonneg ha hb i j)
  exact ⟨i, Finset.mem_univ _, by simpa [weight, cell] using mul_pos (ha i) (hb j)⟩

/-- A nonempty masked bank with positive field weights has a positive normalizer. -/
theorem partition_pos {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty) :
    0 < partition s a b := by
  obtain ⟨⟨i, j⟩, mem⟩ := nonempty
  apply Finset.sum_pos' (fun i _ => Finset.sum_nonneg (fun j _ => weight_nonneg ha hb i j))
  exact ⟨i, Finset.mem_univ _, rowMass_pos ha hb (row_active mem)⟩

/-- Joint and marginal masses are the normalized sums of the same finite distribution. -/
theorem normalized_marginals {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty) :
    (∑ i, ∑ j, joint s a b i j) = 1 ∧
      (∀ i, (∑ j, joint s a b i j) = rowProb s a b i) ∧
      (∀ j, (∑ i, joint s a b i j) = colProb s a b j) := by
  have hZ := partition_pos ha hb nonempty
  have hRow : ∀ i, (∑ j, joint s a b i j) = rowProb s a b i := by
    intro i
    simp only [joint, rowProb, rowMass, div_eq_mul_inv, Finset.sum_mul]
  refine ⟨?_, hRow, ?_⟩
  · simp only [hRow, rowProb, div_eq_mul_inv, ← Finset.sum_mul]
    change partition s a b * (partition s a b)⁻¹ = 1
    exact mul_inv_cancel₀ (ne_of_gt hZ)
  · intro j
    simp only [joint, colProb, colMass, div_eq_mul_inv, Finset.sum_mul]

/-- Every hole between two active projections has negative row/column indicator covariance. -/
theorem missing_active_covariance {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty)
    {i : Row} {j : Col} (ri : i ∈ activeRows s) (cj : j ∈ activeCols s) (hole : (i, j) ∉ s) :
    indicatorCovariance s a b i j = -(rowProb s a b i * colProb s a b j) ∧
      indicatorCovariance s a b i j < 0 := by
  have hZ := partition_pos ha hb nonempty
  have hr : 0 < rowProb s a b i := div_pos (rowMass_pos ha hb ri) hZ
  have hc : 0 < colProb s a b j := div_pos (colMass_pos ha hb cj) hZ
  simp only [indicatorCovariance, joint, weight, if_neg hole, zero_div, zero_sub]
  exact ⟨True.intro, neg_lt_zero.mpr (mul_pos hr hc)⟩

/-- A full active rectangle is independent at every choice of positive product weights. -/
theorem rectangle_gives_independence {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty)
    (rect : s = (activeRows s) ×ˢ (activeCols s)) :
    ∀ i j, joint s a b i j = rowProb s a b i * colProb s a b j := by
  let ar (i : Row) := if i ∈ activeRows s then a i else 0
  let bc (j : Col) := if j ∈ activeCols s then b j else 0
  have factor : ∀ i j, weight s a b i j = ar i * bc j := by
    intro i j
    have mask : (i, j) ∈ s ↔ i ∈ activeRows s ∧ j ∈ activeCols s := by
      exact (congrArg (fun t : Bank Row Col => (i, j) ∈ t) rect).to_iff.trans Finset.mem_product
    by_cases ri : i ∈ activeRows s <;> by_cases cj : j ∈ activeCols s <;>
      simp [weight, mask, ar, bc, ri, cj]
  have zFactor : partition s a b = (∑ i, ar i) * (∑ j, bc j) := by
    simp only [partition, factor, Fintype.sum_mul_sum]
  have hr : ∀ i, rowMass s a b i = ar i * ∑ j, bc j := by
    intro i
    simp only [rowMass, factor, Finset.mul_sum]
  have hc : ∀ j, colMass s a b j = (∑ i, ar i) * bc j := by
    intro j
    simp only [colMass, factor, Finset.sum_mul]
  intro i j
  have zNZ := ne_of_gt (partition_pos ha hb nonempty)
  unfold joint rowProb colProb
  rw [factor, hr, hc]
  field_simp
  rw [zFactor]
  ring

/-- Independence at any one strictly positive product point forces rectangle support. -/
theorem independence_iff_rectangle {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty) :
    (∀ i j, joint s a b i j = rowProb s a b i * colProb s a b j) ↔
      s = (activeRows s) ×ˢ (activeCols s) := by
  constructor
  · intro independent
    ext ⟨i, j⟩
    rw [Finset.mem_product]
    constructor
    · exact fun h => ⟨row_active h, col_active h⟩
    · rintro ⟨ri, cj⟩
      by_contra hole
      have negative := (missing_active_covariance ha hb nonempty ri cj hole).2
      unfold indicatorCovariance at negative
      rw [independent i j, sub_self] at negative
      exact (lt_irrefl 0) negative
  · exact rectangle_gives_independence ha hb nonempty

/-- Vanishing of the full cross-indicator covariance block is equivalent to rectangular support. -/
theorem zero_cross_covariance_iff_rectangle {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty) :
    (∀ i j, indicatorCovariance s a b i j = 0) ↔ s = (activeRows s) ×ˢ (activeCols s) := by
  simpa only [indicatorCovariance, sub_eq_zero] using independence_iff_rectangle ha hb nonempty

omit [Fintype Row] [Fintype Col] in
/-- Maximizing the raw field scores separately is sufficient for the joint additive score
when the resulting cell is admissible. -/
theorem field_argmax_exact_if_admissible {s : Bank Row Col} {u : Row → ℝ} {v : Col → ℝ}
    {i0 : Row} {j0 : Col} (cell : (i0, j0) ∈ s)
    (ri : ∀ i ∈ activeRows s, u i ≤ u i0) (cj : ∀ j ∈ activeCols s, v j ≤ v j0) :
    (i0, j0) ∈ s ∧ ∀ i j, (i, j) ∈ s → u i + v j ≤ u i0 + v j0 := by
  exact ⟨cell, fun i j h => add_le_add (ri i (row_active h)) (cj j (col_active h))⟩

noncomputable def tiltFactor {α : Type*} [DecidableEq α] (pivot : α) (t : ℝ) (i : α) : ℝ :=
  if i = pivot then Real.exp t else 1

private theorem tilt_factor_pos {α : Type*} [DecidableEq α] (pivot : α) (t : ℝ) (i : α) :
    0 < tiltFactor pivot t i := by
  unfold tiltFactor
  split_ifs
  · exact Real.exp_pos _
  · exact one_pos

private theorem sum_one_tilt {α : Type*} [Fintype α] [DecidableEq α] (v : α → ℝ)
    (pivot : α) (t : ℝ) :
    (∑ i, v i * tiltFactor pivot t i) = (∑ i, v i) + (Real.exp t - 1) * v pivot := by
  calc
    _ = ∑ i, (v i + if i = pivot then (Real.exp t - 1) * v i else 0) := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases equal : i = pivot
      · simp [tiltFactor, equal]
        ring
      · simp [tiltFactor, equal]
    _ = _ := by simp [Finset.sum_add_distrib, Finset.sum_ite_eq']

/-- Perturb one row log weight and one column log weight. -/
noncomputable def tiltedPartition (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ)
    (i : Row) (j : Col) (x y : ℝ) : ℝ :=
  ∑ r, (∑ c, weight s a b r c * tiltFactor j y c) * tiltFactor i x r

/-- A finite two-coordinate tilt expands into total, marginal and intersection masses. -/
theorem two_tilt_expansion (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ)
    (i : Row) (j : Col) (x y : ℝ) :
    tiltedPartition s a b i j x y =
      partition s a b + (Real.exp y - 1) * colMass s a b j +
        (Real.exp x - 1) * (rowMass s a b i + (Real.exp y - 1) * weight s a b i j) := by
  unfold tiltedPartition
  rw [sum_one_tilt]
  simp_rw [sum_one_tilt]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  rfl

private theorem tilted_partition_pos {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty)
    (i : Row) (j : Col) (x y : ℝ) : 0 < tiltedPartition s a b i j x y := by
  obtain ⟨⟨r, c⟩, found⟩ := nonempty
  have hw : ∀ u v, 0 ≤ weight s a b u v * tiltFactor j y v :=
    fun u v => mul_nonneg (weight_nonneg ha hb u v) (le_of_lt (tilt_factor_pos j y v))
  unfold tiltedPartition
  apply Finset.sum_pos' (fun u _ =>
    mul_nonneg (Finset.sum_nonneg (fun v _ => hw u v)) (le_of_lt (tilt_factor_pos i x u)))
  refine ⟨r, Finset.mem_univ _, mul_pos ?_ (tilt_factor_pos i x r)⟩
  apply Finset.sum_pos' (fun v _ => hw r v)
  refine ⟨c, Finset.mem_univ _, mul_pos ?_ (tilt_factor_pos j y c)⟩
  simpa [weight, found] using mul_pos (ha r) (hb c)

noncomputable def rowSlope (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ)
    (i : Row) (j : Col) (y : ℝ) : ℝ :=
  (rowMass s a b i + (Real.exp y - 1) * weight s a b i j) /
    (partition s a b + (Real.exp y - 1) * colMass s a b j)

/-- The actual first log-partition derivative in the selected row coordinate. -/
theorem row_log_tilt_derivative {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty)
    (i : Row) (j : Col) (y : ℝ) :
    HasDerivAt (fun x => Real.log (tiltedPartition s a b i j x y))
      (rowSlope s a b i j y) 0 := by
  let base := partition s a b + (Real.exp y - 1) * colMass s a b j
  let mass := rowMass s a b i + (Real.exp y - 1) * weight s a b i j
  have hBase : 0 < base := by
    have hp := tilted_partition_pos ha hb nonempty i j 0 y
    simpa [two_tilt_expansion, base] using hp
  have hInner : HasDerivAt (fun x : ℝ => base + (Real.exp x - 1) * mass) mass 0 := by
    simpa using (((Real.hasDerivAt_exp 0).sub_const 1).mul_const mass).const_add base
  have hLog := (Real.hasDerivAt_log (x := base + (Real.exp 0 - 1) * mass)
    (by simpa using ne_of_gt hBase)).comp 0 hInner
  have hFunction : (fun x => Real.log (tiltedPartition s a b i j x y)) =
      Real.log ∘ (fun x : ℝ => base + (Real.exp x - 1) * mass) := by
    funext x
    exact congrArg Real.log (two_tilt_expansion s a b i j x y)
  rw [hFunction]
  simpa [rowSlope, base, mass, div_eq_mul_inv, mul_comm] using hLog

/-- The derivative of the row slope in the selected column coordinate is covariance. -/
theorem row_slope_col_derivative {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty)
    (i : Row) (j : Col) :
    HasDerivAt (rowSlope s a b i j) (indicatorCovariance s a b i j) 0 := by
  let w := weight s a b i j
  let r := rowMass s a b i
  let c := colMass s a b j
  let z := partition s a b
  have zNZ : z ≠ 0 := ne_of_gt (partition_pos ha hb nonempty)
  have hN : HasDerivAt (fun y : ℝ => r + (Real.exp y - 1) * w) w 0 := by
    simpa using (((Real.hasDerivAt_exp 0).sub_const 1).mul_const w).const_add r
  have hD : HasDerivAt (fun y : ℝ => z + (Real.exp y - 1) * c) c 0 := by
    simpa using (((Real.hasDerivAt_exp 0).sub_const 1).mul_const c).const_add z
  convert hN.div hD (by simpa using zNZ) using 1
  change w / z - r / z * (c / z) =
    (w * (z + (Real.exp 0 - 1) * c) - (r + (Real.exp 0 - 1) * w) * c) /
      (z + (Real.exp 0 - 1) * c) ^ 2
  simp only [Real.exp_zero, sub_self, zero_mul, add_zero]
  field_simp

/-- Actual iterated partial derivative, evaluated at the arbitrary positive base weights. -/
noncomputable def mixedLogCurvature (s : Bank Row Col) (a : Row → ℝ) (b : Col → ℝ)
    (i : Row) (j : Col) : ℝ :=
  deriv (fun y => deriv (fun x => Real.log (tiltedPartition s a b i j x y)) 0) 0

/-- The row-then-column log-partition curvature is exactly the indicator covariance. -/
theorem mixed_log_curvature_eq_covariance {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty)
    (i : Row) (j : Col) :
    mixedLogCurvature s a b i j = indicatorCovariance s a b i j := by
  have hFun : (fun y => deriv (fun x => Real.log (tiltedPartition s a b i j x y)) 0) =
      rowSlope s a b i j := by
    funext y
    exact (row_log_tilt_derivative ha hb nonempty i j y).deriv
  unfold mixedLogCurvature
  rw [hFun]
  exact (row_slope_col_derivative ha hb nonempty i j).deriv

/-- Every missing active cell gives strict negative mixed curvature at every finite point. -/
theorem missing_active_mixed_curvature_neg {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty)
    {i : Row} {j : Col} (ri : i ∈ activeRows s) (cj : j ∈ activeCols s) (hole : (i, j) ∉ s) :
    mixedLogCurvature s a b i j < 0 := by
  rw [mixed_log_curvature_eq_covariance ha hb nonempty]
  exact (missing_active_covariance ha hb nonempty ri cj hole).2

/-- A zero cross block at one finite positive point is already a rectangle certificate. -/
theorem zero_mixed_at_one_point_iff_rectangle {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (nonempty : s.Nonempty) :
    (∀ i j, mixedLogCurvature s a b i j = 0) ↔ s = (activeRows s) ×ˢ (activeCols s) := by
  simp only [mixed_log_curvature_eq_covariance ha hb nonempty]
  exact zero_cross_covariance_iff_rectangle ha hb nonempty

/-- The full mixed block vanishes at every finite positive point exactly on active rectangles. -/
theorem zero_mixed_everywhere_iff_rectangle (s : Bank Row Col) (nonempty : s.Nonempty) :
    (∀ (a : Row → ℝ) (b : Col → ℝ), (∀ i, 0 < a i) → (∀ j, 0 < b j) →
      ∀ i j, mixedLogCurvature s a b i j = 0) ↔ s = (activeRows s) ×ˢ (activeCols s) := by
  constructor
  · intro h
    have hOne : 0 < (1 : ℝ) := one_pos
    exact (zero_mixed_at_one_point_iff_rectangle (a := fun _ => 1) (b := fun _ => 1)
      (fun _ => hOne) (fun _ => hOne) nonempty).mp (h (fun _ => 1) (fun _ => 1)
        (fun _ => hOne) (fun _ => hOne))
  · intro h a b ha hb
    exact (zero_mixed_at_one_point_iff_rectangle ha hb nonempty).mpr h

omit [Fintype Row] [Fintype Col] in
/-- Positive product weights are precisely exponentiated additive field logits on admissible cells. -/
theorem weight_is_exp_of_additive_logs {s : Bank Row Col} {a : Row → ℝ} {b : Col → ℝ}
    {i : Row} {j : Col} (ha : 0 < a i) (hb : 0 < b j) (cell : (i, j) ∈ s) :
    weight s a b i j = Real.exp (Real.log (a i) + Real.log (b j)) := by
  simp [weight, cell, Real.exp_add, Real.exp_log ha, Real.exp_log hb]

def missingModeBank : Bank (Fin 2) (Fin 3) := {(0, 1), (0, 2), (1, 0)}

noncomputable def missingModeRows (i : Fin 2) : ℝ := if i = 0 then 2 else 1

noncomputable def missingModeCols (j : Fin 3) : ℝ := if j = 0 then 3 else 1

/-- Even unique marginal modes may pick a hole in an additive-score bank. -/
theorem unique_marginal_modes_can_be_missing :
    rowProb missingModeBank missingModeRows missingModeCols 0 = 4 / 7 ∧
    rowProb missingModeBank missingModeRows missingModeCols 1 = 3 / 7 ∧
    colProb missingModeBank missingModeRows missingModeCols 0 = 3 / 7 ∧
    colProb missingModeBank missingModeRows missingModeCols 1 = 2 / 7 ∧
    colProb missingModeBank missingModeRows missingModeCols 2 = 2 / 7 ∧
    (0, 0) ∉ missingModeBank := by
  have h02 : (0 : Fin 3) ≠ 2 := by decide
  have h20 : (2 : Fin 3) ≠ 0 := by decide
  norm_num [rowProb, colProb, partition, rowMass, colMass, weight, missingModeBank,
    missingModeRows, missingModeCols, Fin.sum_univ_two, Fin.sum_univ_three, h02, h20]

def inferiorModeBank : Bank (Fin 2) (Fin 2) := {(0, 0), (0, 1), (1, 0)}

noncomputable def inferiorModeRows (i : Fin 2) : ℝ := if i = 0 then 3 else 2

noncomputable def inferiorModeCols (j : Fin 2) : ℝ := if j = 0 then 2 else 3

/-- Even if their cell exists, unique marginal modes may rank below the joint winner. -/
theorem unique_marginal_modes_can_be_inferior :
    rowProb inferiorModeBank inferiorModeRows inferiorModeCols 1 <
      rowProb inferiorModeBank inferiorModeRows inferiorModeCols 0 ∧
    colProb inferiorModeBank inferiorModeRows inferiorModeCols 1 <
      colProb inferiorModeBank inferiorModeRows inferiorModeCols 0 ∧
    (0, 0) ∈ inferiorModeBank ∧ (0, 1) ∈ inferiorModeBank ∧
    joint inferiorModeBank inferiorModeRows inferiorModeCols 0 0 = 6 / 19 ∧
    joint inferiorModeBank inferiorModeRows inferiorModeCols 0 1 = 9 / 19 := by
  norm_num [rowProb, colProb, partition, rowMass, colMass, joint, weight, inferiorModeBank,
    inferiorModeRows, inferiorModeCols, Fin.sum_univ_two]

end KAM.NonrectangularFieldGeometry
