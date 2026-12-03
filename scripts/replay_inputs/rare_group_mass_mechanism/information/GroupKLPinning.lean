import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.GroupKLPinning

open scoped BigOperators

variable {I : Type*} [Fintype I] [DecidableEq I]

noncomputable def mass (s : Finset I) (p : I → ℝ) : ℝ := ∑ i ∈ s, p i

noncomputable def divergence (p q : I → ℝ) : ℝ :=
  ∑ i, p i * Real.log (p i / q i)

noncomputable def bernoulli (a b : ℝ) : ℝ :=
  a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b))

noncomputable def conditionalDivergence (s : Finset I) (p q : I → ℝ) : ℝ :=
  ∑ i ∈ s, (p i / mass s p) * Real.log ((p i / mass s p) / (q i / mass s q))

noncomputable def replaceMasses (s : Finset I) (q : I → ℝ) (a b : ℝ) (i : I) : ℝ :=
  q i * (if i ∈ s then a / mass s q else b / mass sᶜ q)

theorem complementary_mass (s : Finset I) (p : I → ℝ) (hp : ∑ i, p i = 1) :
    mass sᶜ p = 1 - mass s p := by
  have split : mass s p + mass sᶜ p = 1 := (Finset.sum_add_sum_compl s p).trans hp
  linarith

omit [Fintype I] [DecidableEq I] in
theorem positive_group_mass (s : Finset I) (p : I → ℝ)
    (hp : ∀ i, 0 < p i) (hs : s.Nonempty) : 0 < mass s p :=
  Finset.sum_pos (fun i _ => hp i) hs

theorem replace_positive (s : Finset I) (q : I → ℝ) (a b : ℝ)
    (hq : ∀ i, 0 < q i) (hin : 0 < mass s q) (hout : 0 < mass sᶜ q)
    (ha : 0 < a) (hb : 0 < b) (i : I) : 0 < replaceMasses s q a b i := by
  by_cases hi : i ∈ s
  · simpa only [replaceMasses, if_pos hi] using mul_pos (hq i) (div_pos ha hin)
  · simpa only [replaceMasses, if_neg hi] using mul_pos (hq i) (div_pos hb hout)

theorem replacement_group_masses (s : Finset I) (q : I → ℝ) (a b : ℝ)
    (hin : mass s q ≠ 0) (hout : mass sᶜ q ≠ 0) :
    mass s (replaceMasses s q a b) = a ∧ mass sᶜ (replaceMasses s q a b) = b := by
  constructor
  · calc
      _ = ∑ i ∈ s, q i * (a / mass s q) :=
        Finset.sum_congr rfl (fun i hi => by simp only [replaceMasses, if_pos hi])
      _ = _ := by rw [← Finset.sum_mul, ← mass]; field_simp
  · calc
      _ = ∑ i ∈ sᶜ, q i * (b / mass sᶜ q) :=
        Finset.sum_congr rfl (fun i hi => by simp only [replaceMasses, if_neg (Finset.mem_compl.mp hi)])
      _ = _ := by rw [← Finset.sum_mul, ← mass]; field_simp

theorem replacement_preserves_conditionals (s : Finset I) (q : I → ℝ) (a b : ℝ)
    (hin : mass s q ≠ 0) (hout : mass sᶜ q ≠ 0) (ha : a ≠ 0) (hb : b ≠ 0) :
    (∀ i ∈ s, replaceMasses s q a b i / mass s (replaceMasses s q a b) = q i / mass s q) ∧
    (∀ i ∈ sᶜ, replaceMasses s q a b i / mass sᶜ (replaceMasses s q a b) = q i / mass sᶜ q) := by
  have hm := replacement_group_masses s q a b hin hout
  constructor
  · intro i hi
    rw [hm.1, replaceMasses, if_pos hi]
    field_simp
  · intro i hi
    rw [hm.2, replaceMasses, if_neg (Finset.mem_compl.mp hi)]
    field_simp

omit [DecidableEq I] in
theorem divergence_delta (p q r : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hr : ∀ i, 0 < r i) :
    divergence p q - divergence p r = ∑ i, p i * Real.log (r i / q i) := by
  unfold divergence
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Real.log_div (hp i).ne' (hq i).ne', Real.log_div (hp i).ne' (hr i).ne',
    Real.log_div (hr i).ne' (hq i).ne']
  ring

theorem mass_replacement_delta (s : Finset I) (p q : I → ℝ) (a b : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hin : 0 < mass s q) (hout : 0 < mass sᶜ q)
    (ha : 0 < a) (hb : 0 < b) :
    divergence p q - divergence p (replaceMasses s q a b) =
      mass s p * Real.log (a / mass s q) + mass sᶜ p * Real.log (b / mass sᶜ q) := by
  rw [divergence_delta p q _ hp hq (replace_positive s q a b hq hin hout ha hb)]
  let f := fun i => p i * Real.log (replaceMasses s q a b i / q i)
  change (∑ i, f i) = _
  rw [← Finset.sum_add_sum_compl s f]
  have row (i : I) : replaceMasses s q a b i / q i =
      (if i ∈ s then a / mass s q else b / mass sᶜ q) := by
    unfold replaceMasses
    rw [mul_comm, mul_div_cancel_right₀ _ (hq i).ne']
  congr 1
  · calc
      _ = ∑ i ∈ s, p i * Real.log (a / mass s q) :=
        Finset.sum_congr rfl (fun i hi => by simp only [f, row, if_pos hi])
      _ = _ := (Finset.sum_mul ..).symm
  · calc
      _ = ∑ i ∈ sᶜ, p i * Real.log (b / mass sᶜ q) :=
        Finset.sum_congr rfl (fun i hi => by simp only [f, row, if_neg (Finset.mem_compl.mp hi)])
      _ = _ := (Finset.sum_mul ..).symm

theorem pinning_removes_group_KL (s : Finset I) (p q : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (pn : ∑ i, p i = 1) (qn : ∑ i, q i = 1)
    (hs : s.Nonempty) (hc : sᶜ.Nonempty) :
    divergence p q - divergence p (replaceMasses s q (mass s p) (mass sᶜ p)) =
      bernoulli (mass s p) (mass s q) := by
  rw [mass_replacement_delta s p q _ _ hp hq
    (positive_group_mass s q hq hs) (positive_group_mass sᶜ q hq hc)
    (positive_group_mass s p hp hs) (positive_group_mass sᶜ p hp hc),
    complementary_mass s p pn, complementary_mass s q qn]
  rfl

omit [Fintype I] [DecidableEq I] in
theorem group_KL_contribution (s : Finset I) (p q : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (P : 0 < mass s p) (Q : 0 < mass s q) :
    (∑ i ∈ s, p i * Real.log (p i / q i)) =
      mass s p * Real.log (mass s p / mass s q) + mass s p * conditionalDivergence s p q := by
  unfold conditionalDivergence
  rw [Finset.mul_sum, show mass s p = ∑ i ∈ s, p i from rfl, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  change _ = p i * Real.log (mass s p / mass s q) +
    mass s p * (p i / mass s p * Real.log ((p i / mass s p) / (q i / mass s q)))
  rw [← mul_assoc, mul_div_cancel₀ _ P.ne', Real.log_div (hp i).ne' (hq i).ne',
    Real.log_div P.ne' Q.ne', Real.log_div (div_pos (hp i) P).ne' (div_pos (hq i) Q).ne',
    Real.log_div (hp i).ne' P.ne', Real.log_div (hq i).ne' Q.ne']
  ring

theorem finite_two_group_KL_chain_rule (s : Finset I) (p q : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (pn : ∑ i, p i = 1) (qn : ∑ i, q i = 1)
    (hs : s.Nonempty) (hc : sᶜ.Nonempty) :
    divergence p q = bernoulli (mass s p) (mass s q) +
      (mass s p * conditionalDivergence s p q + mass sᶜ p * conditionalDivergence sᶜ p q) := by
  unfold divergence bernoulli
  rw [← Finset.sum_add_sum_compl s (fun i => p i * Real.log (p i / q i)),
    group_KL_contribution s p q hp hq (positive_group_mass s p hp hs) (positive_group_mass s q hq hs),
    group_KL_contribution sᶜ p q hp hq (positive_group_mass sᶜ p hp hc) (positive_group_mass sᶜ q hq hc),
    ← complementary_mass s p pn, ← complementary_mass s q qn]
  ring

theorem slot_nll_delta (s : Finset I) (q : I → ℝ) (a b : ℝ)
    (hq : ∀ i, 0 < q i) (hin : 0 < mass s q) (hout : 0 < mass sᶜ q)
    (ha : 0 < a) (hb : 0 < b) (i : I) :
    -Real.log (q i) - (-Real.log (replaceMasses s q a b i)) =
      if i ∈ s then Real.log (a / mass s q) else Real.log (b / mass sᶜ q) := by
  by_cases hi : i ∈ s
  · rw [replaceMasses, if_pos hi, if_pos hi,
      Real.log_mul (hq i).ne' (div_pos ha hin).ne']
    ring
  · rw [replaceMasses, if_neg hi, if_neg hi,
      Real.log_mul (hq i).ne' (div_pos hb hout).ne']
    ring

theorem bernoulli_zero_self (a : ℝ) (ha : 0 < a) (ha₁ : a < 1) :
    bernoulli a a = 0 := by
  simp only [bernoulli, div_self ha.ne', div_self (sub_pos.mpr ha₁).ne',
    Real.log_one, mul_zero, add_zero]

theorem bernoulli_positive_of_ne (a b : ℝ) (ha : 0 < a) (ha₁ : a < 1)
    (hb : 0 < b) (hb₁ : b < 1) (hne : a ≠ b) : 0 < bernoulli a b := by
  have ha' := sub_pos.mpr ha₁
  have hb' := sub_pos.mpr hb₁
  have neq : b / a ≠ 1 := by
    intro h
    apply hne
    simpa only [one_mul] using ((div_eq_iff ha.ne').mp h).symm
  have first := mul_lt_mul_of_pos_left
    (Real.log_lt_sub_one_of_pos (div_pos hb ha) neq) ha
  have last := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos hb' ha')) ha'.le
  have eq₁ : a * (b / a - 1) = b - a := by field_simp
  have eq₂ : (1 - a) * ((1 - b) / (1 - a) - 1) = a - b := by
    field_simp [ha'.ne']
    ring
  rw [eq₁, Real.log_div hb.ne' ha.ne'] at first
  rw [eq₂, Real.log_div hb'.ne' ha'.ne'] at last
  unfold bernoulli
  rw [Real.log_div ha.ne' hb.ne', Real.log_div ha'.ne' hb'.ne']
  linarith

theorem KL_excess_over_pinned_mass (s : Finset I) (p q : I → ℝ) (a : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (pn : ∑ i, p i = 1)
    (hs : s.Nonempty) (hc : sᶜ.Nonempty) (ha : 0 < a) (ha₁ : a < 1) :
    divergence p (replaceMasses s q a (1 - a)) -
        divergence p (replaceMasses s q (mass s p) (mass sᶜ p)) =
      bernoulli (mass s p) a := by
  have P := positive_group_mass s p hp hs
  have Pc := positive_group_mass sᶜ p hp hc
  have Q := positive_group_mass s q hq hs
  have Qc := positive_group_mass sᶜ q hq hc
  have first := mass_replacement_delta s p q a (1 - a) hp hq Q Qc ha (sub_pos.mpr ha₁)
  have pin := mass_replacement_delta s p q (mass s p) (mass sᶜ p) hp hq Q Qc P Pc
  calc
    _ = (divergence p q - divergence p (replaceMasses s q (mass s p) (mass sᶜ p))) -
        (divergence p q - divergence p (replaceMasses s q a (1 - a))) := by ring
    _ = _ := by
      unfold bernoulli
      rw [pin, first, ← complementary_mass s p pn]
      rw [Real.log_div P.ne' Q.ne', Real.log_div Pc.ne' Qc.ne',
        Real.log_div ha.ne' Q.ne', Real.log_div (sub_pos.mpr ha₁).ne' Qc.ne',
        Real.log_div P.ne' ha.ne', Real.log_div Pc.ne' (sub_pos.mpr ha₁).ne']
      ring

theorem pinned_mass_unique_KL_minimizer (s : Finset I) (p q : I → ℝ) (a : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (pn : ∑ i, p i = 1)
    (hs : s.Nonempty) (hc : sᶜ.Nonempty) (ha : 0 < a) (ha₁ : a < 1) :
    divergence p (replaceMasses s q a (1 - a)) >
      divergence p (replaceMasses s q (mass s p) (mass sᶜ p)) ↔ a ≠ mass s p := by
  have P := positive_group_mass s p hp hs
  have Pc := positive_group_mass sᶜ p hp hc
  rw [complementary_mass s p pn] at Pc
  change divergence p (replaceMasses s q (mass s p) (mass sᶜ p)) <
    divergence p (replaceMasses s q a (1 - a)) ↔ a ≠ mass s p
  rw [← sub_pos, KL_excess_over_pinned_mass s p q a hp hq pn hs hc ha ha₁]
  constructor
  · intro h eq
    rw [eq, bernoulli_zero_self _ P (sub_pos.mp Pc)] at h
    exact (lt_irrefl _ h)
  · exact fun h => bernoulli_positive_of_ne _ _ P (sub_pos.mp Pc) ha ha₁ (Ne.symm h)

end KAM.GroupKLPinning
