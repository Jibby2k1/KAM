import Certificate
open Real Finset
noncomputable section
namespace Coupled
variable {V I : Type*} [Fintype V] [Fintype I]

def part (s : Finset V) (x : V → ℝ) := ∑ v ∈ s, exp (x v)
def restricted (s : Finset V) (z : I → V → ℝ) (y : I → V) (b : V → ℝ) :=
  ∑ i, (log (part s (z i + b)) - (z i + b) (y i))
def attenuate [DecidableEq V] (s : Finset V) (b : V → ℝ) (a : ℝ) :=
  fun v => if v ∈ s then b v else b v + log a

variable {s : Finset V} {y : I → V}

omit [Fintype V] in
theorem part_pos {v : V} (hv : v ∈ s) (x : V → ℝ) : 0 < part s x :=
  sum_pos (fun _ _ => exp_pos _) ⟨v, hv⟩

omit [Fintype V] in
theorem restricted_nonneg (hy : ∀ i, y i ∈ s) (z : I → V → ℝ) (b : V → ℝ) :
    0 ≤ restricted s z y b := by
  apply sum_nonneg
  intro i _
  apply sub_nonneg.mpr
  have h := single_le_sum (s := s) (f := fun v => exp ((z i + b) v))
    (fun _ _ => (exp_pos _).le) (hy i)
  simpa only [part, log_exp] using log_le_log (exp_pos _) h

theorem restricted_le (hy : ∀ i, y i ∈ s) (z : I → V → ℝ) (b : V → ℝ) :
    restricted s z y b ≤ nll z y b := by
  apply sum_le_sum
  intro i _
  apply sub_le_sub _ le_rfl
  apply log_le_log (part_pos (hy i) _)
  exact sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun _ _ _ => (exp_pos _).le)

variable [DecidableEq V]

theorem attenuate_normalizer (s : Finset V) (z b : V → ℝ) {a : ℝ} (ha : 0 < a) :
    normalizer (z + attenuate s b a) = part s (z + b) + part sᶜ (z + b) * a := by
  rw [normalizer, ← sum_add_sum_compl s, part, part, sum_mul]
  congr 1
  · apply sum_congr rfl
    intro v hv
    simp only [Pi.add_apply, attenuate, if_pos hv]
  · apply sum_congr rfl
    intro v hv
    simp only [Pi.add_apply, attenuate, if_neg (mem_compl.mp hv), ← add_assoc]
    rw [exp_add, exp_log ha]

theorem log_remainder {w u : ℝ} (hw : 0 < w) (hu : 0 ≤ u) :
    log (w + u) ≤ log w + u / w := by
  have hp := add_pos_of_pos_of_nonneg hw hu
  have hh := log_le_sub_one_of_pos (div_pos hp hw)
  rw [log_div hp.ne' hw.ne', div_sub_one hw.ne', add_sub_cancel_left] at hh
  linarith

def ratioSum (s : Finset V) (z : I → V → ℝ) (b : V → ℝ) :=
  ∑ i, part sᶜ (z i + b) / part s (z i + b)

theorem finite_approximation (hy : ∀ i, y i ∈ s) (z : I → V → ℝ) (b : V → ℝ)
    {a : ℝ} (ha : 0 < a) :
    nll z y (attenuate s b a) ≤ restricted s z y b + ratioSum s z b * a := by
  rw [nll, restricted, ratioSum, sum_mul, ← sum_add_distrib]
  apply sum_le_sum
  intro i _
  rw [attenuate_normalizer s _ _ ha]
  have he : (z i + attenuate s b a) (y i) = (z i + b) (y i) := by
    simp [attenuate, hy i]
  have hn : 0 ≤ part sᶜ (z i + b) := sum_nonneg (fun _ _ => (exp_pos _).le)
  have hh := log_remainder (part_pos (hy i) (z i + b)) (mul_nonneg hn ha.le)
  rw [he, div_mul_eq_mul_div]
  linarith

theorem lower_transfer (hy : ∀ i, y i ∈ s) (z : I → V → ℝ)
    {l : ℝ} (hl : ∀ c, l ≤ nll z y c) (b : V → ℝ) : l ≤ restricted s z y b := by
  by_contra! h
  have hn : 0 ≤ ratioSum s z b := by
    apply sum_nonneg
    intro i _
    exact div_nonneg (sum_nonneg (fun _ _ => (exp_pos _).le)) (part_pos (hy i) _).le
  let a := (l - restricted s z y b) / (ratioSum s z b + 1)
  have hd : 0 < ratioSum s z b + 1 := by linarith
  have ha : 0 < a := div_pos (sub_pos.mpr h) hd
  have he : a * (ratioSum s z b + 1) = l - restricted s z y b :=
    div_mul_cancel₀ _ hd.ne'
  have hm := (hl _).trans (finite_approximation hy z b ha)
  linarith

theorem same_infimum (hy : ∀ i, y i ∈ s) (z : I → V → ℝ) :
    (⨅ b, nll z y b) = ⨅ b, restricted s z y b := by
  have hr : BddBelow (Set.range (restricted s z y)) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨b, rfl⟩
    exact restricted_nonneg hy z b
  have hf : BddBelow (Set.range (nll z y)) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨b, rfl⟩
    exact (restricted_nonneg hy z b).trans (restricted_le hy z b)
  exact le_antisymm (le_ciInf (lower_transfer hy z (ciInf_le hf)))
    (le_ciInf (fun b => (ciInf_le hr b).trans (restricted_le hy z b)))

theorem enclosure [Nonempty V] {r : I → V → ℝ}
    (hr : ∀ i v, 0 ≤ r i v) (hs : ∀ i, ∑ v, r i v = 1) (hc : column r = observed y)
    (hy : ∀ i, y i ∈ s) (z : I → V → ℝ) (b : V → ℝ) :
    lower z r y ≤ (⨅ c, nll z y c) ∧ (⨅ c, nll z y c) ≤ restricted s z y b := by
  refine ⟨le_ciInf (certificate hr hs hc z), ?_⟩
  rw [same_infimum hy z]
  apply ciInf_le
  refine ⟨0, ?_⟩
  rintro _ ⟨c, rfl⟩
  exact restricted_nonneg hy z c

def scaled (a : I → V → ℕ) (m : ℕ) (i : I) (v : V) := (a i v : ℝ) / m

theorem integer_witness {a : I → V → ℕ} {m : ℕ} (hm : 0 < m)
    (hs : ∀ i, ∑ v, a i v = m)
    (hc : ∀ v, ∑ i, a i v = m * (∑ i, if y i = v then (1 : ℕ) else 0)) :
    (∀ i v, 0 ≤ scaled a m i v) ∧
      (∀ i, ∑ v, scaled a m i v = 1) ∧ column (scaled a m) = observed y := by
  have hn : (m : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm).ne'
  refine ⟨fun i v => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _), ?_, ?_⟩
  · intro i
    simp only [scaled, div_eq_mul_inv, ← sum_mul, ← Nat.cast_sum, hs]
    exact mul_inv_cancel₀ hn
  · funext v
    simp only [column, scaled, observed, div_eq_mul_inv, ← sum_mul, ← Nat.cast_sum, hc]
    simp only [Nat.cast_mul, Nat.cast_sum, Nat.cast_ite, Nat.cast_one, Nat.cast_zero]
    field_simp

end Coupled
#print axioms Coupled.part_pos
#print axioms Coupled.restricted_nonneg
#print axioms Coupled.restricted_le
#print axioms Coupled.attenuate_normalizer
#print axioms Coupled.log_remainder
#print axioms Coupled.finite_approximation
#print axioms Coupled.lower_transfer
#print axioms Coupled.same_infimum
#print axioms Coupled.enclosure
#print axioms Coupled.integer_witness
