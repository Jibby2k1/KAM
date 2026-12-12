import MixtureGeometry

/-!
A joint projection for memory-supported additive mixtures.
The direction is KL(target || forecast). The scalar z is the native fraction,
so the copy fraction in MixtureGeometry is 1-z.
-/
namespace MixtureKL
noncomputable section
open Finset MixtureGeometry
variable {I : Type*} [Fintype I]

def Full (p : I → ℝ) : Prop := (∀ i, 0 < p i) ∧ ∑ i, p i = 1
def kl (q p : I → ℝ) : ℝ := ∑ i, q i * (Real.log (q i) - Real.log (p i))
def candidate (p r : I → ℝ) (x : ℝ) := mix p r (1-x)
variable {p q r v w : I → ℝ} {S : Finset I} {x z : ℝ}

theorem law_of_full (hp : Full p) : Law p := ⟨fun i => (hp.1 i).le, hp.2⟩

-- The strict logarithmic inequality also establishes uniqueness in forecast space.
theorem kl_properties {p q : I → ℝ} (hp : Full p) (hq : Full q) :
    0 ≤ kl q p ∧ (kl q p = 0 ↔ q = p) := by
  let v := fun i => q i * (Real.log (q i) - Real.log (p i)) + (p i - q i)
  have h (i : I) (_ : i ∈ univ) : 0 ≤ v i := by
    have k := mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (hp.1 i) (hq.1 i))) (hq.1 i).le
    rw [Real.log_div (hp.1 i).ne' (hq.1 i).ne', mul_sub (q i) (p i/q i),
      mul_div_cancel₀ _ (hq.1 i).ne'] at k
    unfold v
    linarith
  have he : kl q p = ∑ i, v i := by
    unfold v kl
    rw [sum_add_distrib, sum_sub_distrib, hp.2, hq.2, sub_self, add_zero]
  refine ⟨he.symm ▸ sum_nonneg h, ?_⟩
  constructor
  · intro zero
    rw [he] at zero
    funext i
    have x := (sum_eq_zero_iff_of_nonneg h).mp zero i (mem_univ i)
    unfold v at x
    by_contra ne
    have y := mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos (hp.1 i) (hq.1 i))
        (fun e => ne ((div_eq_one_iff_eq (hq.1 i).ne').mp e).symm)) (hq.1 i)
    rw [Real.log_div (hp.1 i).ne' (hq.1 i).ne', mul_sub (q i) (p i/q i),
      mul_div_cancel₀ _ (hq.1 i).ne'] at y
    linarith
  · rintro rfl
    simp [kl]

theorem three_point (hq : Full q) (hv : Full v) (w : I → ℝ) (c : ℝ) :
    kl q w - kl q v - kl v w =
      ∑ i, (q i - v i) * (Real.log (v i) - Real.log (w i) - c) := by
  have zero : (∑ i, (q i - v i) * c) = 0 := by
    rw [← sum_mul, sum_sub_distrib, hq.2, hv.2, sub_self, zero_mul]
  calc
    _ = kl q w - kl q v - kl v w - ∑ i, (q i - v i) * c := by rw [zero, sub_zero]
    _ = _ := by
      unfold kl
      simp only [← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by ring

theorem valid_copy (hx : 0 < x) (hx1 : x ≤ 1) : Valid (1-x) :=
  ⟨sub_nonneg.mpr hx1, sub_le_self _ hx.le⟩

omit [Fintype I] in
theorem candidate_formula (p r : I → ℝ) (x : ℝ) (i : I) :
    candidate p r x i = x*p i + (1-x)*r i := by simp [candidate, mix, base]

theorem candidate_lower (p : I → ℝ) (hr : Supported S r) (hx1 : x ≤ 1) (i : I) :
    x*p i ≤ candidate p r x i := by
  rw [candidate_formula]
  exact le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr hx1) (hr.1.1 i))

theorem candidate_full (hp : Full p) (hr : Supported S r) (hx : 0 < x) (hx1 : x ≤ 1) :
    Full (candidate p r x) := by
  exact ⟨fun i => (mul_pos hx (hp.1 i)).trans_le (candidate_lower p hr hx1 i),
    (mix_law (law_of_full hp) hr.1 (valid_copy hx hx1)).2⟩

theorem outside_exists (hq : Full q) (hS : mass S q < 1) : ∃ i, i ∉ S := by
  by_contra! h
  have he : S = univ := eq_univ_of_forall h
  rw [he, mass, hq.2] at hS
  exact lt_irrefl _ hS

theorem retained_positive (hq : Full q) (hS : mass S q < 1)
    (hr : Supported S r) (hx : 0 ≤ x) (hw : Full (candidate p r x)) : 0 < x := by
  rcases hx.eq_or_lt with e | h
  · obtain ⟨i, hi⟩ := outside_exists hq hS
    have k := hw.1 i
    simp [candidate_formula, ← e, hr.2 i hi] at k
  · exact h

variable [DecidableEq I]

def proj (S : Finset I) (p q : I → ℝ) (z : ℝ) (i : I) :=
  if i ∈ S then max (z*p i) (q i) else z*p i

omit [Fintype I] in
theorem proj_lower (S : Finset I) (p q : I → ℝ) (z : ℝ) (i : I) :
    z*p i ≤ proj S p q z i := by
  unfold proj
  split
  · exact le_max_left _ _
  · exact le_rfl

theorem proj_full (hp : Full p) (hz : 0 < z) (hn : (∑ i, proj S p q z i) = 1) :
    Full (proj S p q z) :=
  ⟨fun i => (mul_pos hz (hp.1 i)).trans_le (proj_lower S p q z i), hn⟩

theorem proj_feasible (hp : Full p) (hb : 0 < mass S p)
    (hz : 0 < z) (hz1 : z ≤ 1) (hn : (∑ i, proj S p q z i) = 1) :
    ∃ r, Supported S r ∧ candidate p r z = proj S p q z := by
  apply (fixed_iff (law_of_full hp) (law_of_full (proj_full hp hz hn)) hb
    (valid_copy hz hz1)).mpr
  constructor
  · intro i _
    simpa only [base, sub_sub_cancel] using proj_lower S p q z i
  · intro i hi
    simp [base, proj, hi]

/-- Pointwise control after subtracting the outside log ratio. -/
theorem centered_prod (hp : Full p) (q : I → ℝ) (hz : 0 < z)
    (hr : Supported S r) (hx : 0 < x) (hx1 : x ≤ 1) (i : I) :
    0 ≤ (q i - proj S p q z i) *
      (Real.log (proj S p q z i) - Real.log (candidate p r x i) -
        (Real.log z - Real.log x)) := by
  by_cases hi : i ∈ S
  · rw [proj, if_pos hi]
    rcases le_total (z*p i) (q i) with h | h
    · rw [max_eq_right h, sub_self, zero_mul]
    · rw [max_eq_left h]
      apply mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h)
      have hlog := Real.log_le_log (mul_pos hx (hp.1 i)) (candidate_lower p hr hx1 i)
      rw [Real.log_mul hx.ne' (hp.1 i).ne'] at hlog
      rw [Real.log_mul hz.ne' (hp.1 i).ne']
      linarith
  · rw [proj, if_neg hi, candidate_formula, hr.2 i hi, mul_zero, add_zero,
      Real.log_mul hz.ne' (hp.1 i).ne', Real.log_mul hx.ne' (hp.1 i).ne']
    exact le_of_eq (by ring)

/-- A Pythagorean inequality for KL with the forecast in the second argument. -/
theorem pythagorean (hp : Full p) (hq : Full q) (hz : 0 < z)
    (hn : (∑ i, proj S p q z i) = 1) (hr : Supported S r) (hx : 0 < x) (hx1 : x ≤ 1) :
    kl q (proj S p q z) + kl (proj S p q z) (candidate p r x) ≤ kl q (candidate p r x) := by
  have k := three_point hq (proj_full hp hz hn) (candidate p r x) (Real.log z - Real.log x)
  have h := sum_nonneg (s := univ) fun i _ => centered_prod hp q hz hr hx hx1 i
  linarith only [k, h]

theorem optimal_unique (hp : Full p) (hq : Full q) (hz : 0 < z)
    (hn : (∑ i, proj S p q z i) = 1) (hr : Supported S r) (hx : 0 < x) (hx1 : x ≤ 1) :
    kl q (proj S p q z) ≤ kl q (candidate p r x) ∧
    (kl q (proj S p q z) = kl q (candidate p r x) ↔ proj S p q z = candidate p r x) := by
  have py := pythagorean hp hq hz hn hr hx hx1
  have pos := kl_properties (candidate_full hp hr hx hx1) (proj_full hp hz hn)
  refine ⟨by linarith [pos.1], ?_⟩
  constructor
  · intro e
    exact pos.2.mp (by linarith [pos.1])
  · intro e
    rw [e]

theorem total_continuous (S : Finset I) (p q : I → ℝ) :
    Continuous (fun z => ∑ i, proj S p q z i) := by
  apply continuous_finset_sum
  intro i _
  by_cases hi : i ∈ S
  · simp only [proj, if_pos hi]
    exact (continuous_id.mul continuous_const).max continuous_const
  · simp only [proj, if_neg hi]
    exact continuous_id.mul continuous_const

theorem total_strict (hp : Full p) (hq : Full q) (hS : mass S q < 1) :
    StrictMono (fun z => ∑ i, proj S p q z i) := by
  intro x y hxy
  apply sum_lt_sum
  · intro i _
    have k := mul_le_mul_of_nonneg_right hxy.le (hp.1 i).le
    by_cases hi : i ∈ S
    · simp only [proj, if_pos hi]
      exact max_le_max k le_rfl
    · simp only [proj, if_neg hi]
      exact k
  · obtain ⟨i, hi⟩ := outside_exists hq hS
    refine ⟨i, mem_univ i, ?_⟩
    simp only [proj, if_neg hi]
    exact mul_lt_mul_of_pos_right hxy (hp.1 i)

theorem root_exists_unique (hp : Full p) (hq : Full q) (hS : mass S q < 1) :
    ∃! z, 0 < z ∧ z ≤ 1 ∧ (∑ i, proj S p q z i) = 1 := by
  let T := fun z => ∑ i, proj S p q z i
  have t0 : T 0 < 1 := by
    have e : T 0 = mass S q := by
      unfold T mass
      rw [← univ_inter S, ← sum_ite_mem]
      exact sum_congr rfl fun i _ => by simp [proj, (hq.1 i).le]
    exact e.trans_lt hS
  have t1 : 1 ≤ T 1 := by
    apply hp.2.symm.trans_le
    exact sum_le_sum fun i _ => by simpa using proj_lower S p q 1 i
  obtain ⟨z, hz, he⟩ := intermediate_value_Icc (show (0:ℝ) ≤ 1 by norm_num)
    (total_continuous S p q).continuousOn
    (show (1:ℝ) ∈ Set.Icc (T 0) (T 1) from ⟨t0.le, t1⟩)
  refine ⟨z, ⟨?_, hz.2, he⟩, ?_⟩
  · exact lt_of_le_of_ne hz.1 (fun e => t0.ne (by rw [e]; exact he))
  · intro y hy
    exact (total_strict hp hq hS).injective (hy.2.2.trans he.symm)

/-- Crossing of the two TV bounds is exactly the normalization equation. -/
theorem normalize_iff_crossing (S : Finset I) (p : I → ℝ) (hq : Full q) (z : ℝ) :
    (∑ i, proj S p q z i) = 1 ↔
      excess (base p (1-z)) q = outsideDeficit S (base p (1-z)) q := by
  have e : (∑ i, proj S p q z i) - ∑ i, q i =
      excess (base p (1-z)) q - outsideDeficit S (base p (1-z)) q := by
    unfold excess outsideDeficit base
    simp only [← sum_sub_distrib, sub_sub_cancel]
    apply sum_congr rfl
    intro i _
    by_cases hi : i ∈ S <;> simp only [proj, hi, if_true, if_false]
    · rcases le_total (z*p i) (q i) with h | h
      · rw [max_eq_right h, max_eq_right (sub_nonpos.mpr h)]
        ring
      · rw [max_eq_left h, max_eq_left (sub_nonneg.mpr h)]
        ring
    · rcases le_total (z*p i) (q i) with h | h
      · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h)]
        ring
      · rw [max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h)]
        ring
  rw [hq.2] at e
  exact ⟨fun h => by linarith, fun h => by linarith⟩

theorem proj_tv (hp : Full p) (hq : Full q) (hz : 0 < z)
    (hn : (∑ i, proj S p q z i) = 1) :
    tv (proj S p q z) q = excess (base p (1-z)) q := by
  rw [tv_excess (law_of_full (proj_full hp hz hn)) (law_of_full hq)]
  apply sum_congr rfl
  intro i _
  simp only [proj, base, sub_sub_cancel]
  by_cases hi : i ∈ S
  · rw [if_pos hi]
    rcases le_total (z*p i) (q i) with h | h
    · rw [max_eq_right h, sub_self, max_self, max_eq_right (sub_nonpos.mpr h)]
    · rw [max_eq_left h]
  · rw [if_neg hi]

/-- TV comparison includes pure-copy competitors. -/
theorem tv_min (hp : Full p) (hq : Full q) (hb : 0 < mass S p)
    (hz : 0 < z) (hz1 : z ≤ 1) (hn : (∑ i, proj S p q z i) = 1)
    (hr : Supported S r) (hx : Valid x) :
    tv (proj S p q z) q ≤ tv (candidate p r x) q := by
  rw [proj_tv hp hq hz hn]
  exact (crossing (law_of_full hp) (law_of_full hq) hb (valid_copy hz hz1)
    ((normalize_iff_crossing S p hq z).mp hn)).2 _ _
      ⟨sub_nonneg.mpr hx.2, sub_le_self _ hx.1⟩ hr

theorem joint_projection (hp : Full p) (hq : Full q)
    (hb : 0 < mass S p) (hS : mass S q < 1) :
    ∃ z, 0 < z ∧ z ≤ 1 ∧ Full (proj S p q z) ∧
      (∃ s, Supported S s ∧ candidate p s z = proj S p q z) ∧
      ∀ x r, Valid x → Supported S r →
        tv (proj S p q z) q ≤ tv (candidate p r x) q ∧
        (Full (candidate p r x) →
          kl q (proj S p q z) + kl (proj S p q z) (candidate p r x) ≤ kl q (candidate p r x) ∧
          kl q (proj S p q z) ≤ kl q (candidate p r x) ∧
          (kl q (proj S p q z) = kl q (candidate p r x) ↔ proj S p q z = candidate p r x)) := by
  obtain ⟨z, ⟨hz, hz1, hn⟩, _⟩ := root_exists_unique hp hq hS
  refine ⟨z, hz, hz1, proj_full hp hz hn, proj_feasible hp hb hz hz1 hn, ?_⟩
  intro x r hx hr
  refine ⟨tv_min hp hq hb hz hz1 hn hr hx, ?_⟩
  intro hw
  have x0 := retained_positive hq hS hr hx.1 hw
  exact ⟨pythagorean hp hq hz hn hr x0 hx.2, optimal_unique hp hq hz hn hr x0 hx.2⟩

/-- Tightness of the stronger inequality only constrains strictly clipped coordinates. -/
theorem pythagorean_tight (hp : Full p) (hq : Full q) (hz : 0 < z)
    (hn : (∑ i, proj S p q z i) = 1) (hr : Supported S r) (hx : 0 < x) (hx1 : x ≤ 1) :
    kl q (proj S p q z) + kl (proj S p q z) (candidate p r x) = kl q (candidate p r x) ↔
    ∀ i, i ∈ S → q i < z*p i → (1-x)*r i = 0 := by
  have e := three_point hq (proj_full hp hz hn) (candidate p r x) (Real.log z - Real.log x)
  have pos := sum_eq_zero_iff_of_nonneg (s := univ)
    (fun i _ => centered_prod hp q hz hr hx hx1 i)
  rw [← e] at pos
  constructor
  · intro tight i hi hclip
    have zero := pos.mp (by linarith only [tight]) i (mem_univ i)
    rw [proj, if_pos hi, max_eq_left hclip.le] at zero
    by_contra ne
    have inc := lt_of_le_of_ne (mul_nonneg (sub_nonneg.mpr hx1) (hr.1.1 i)) (Ne.symm ne)
    have strict : x*p i < candidate p r x i := by
      rw [candidate_formula]
      exact lt_add_of_pos_right _ inc
    have logstrict := Real.log_lt_log (mul_pos hx (hp.1 i)) strict
    rw [Real.log_mul hx.ne' (hp.1 i).ne'] at logstrict
    apply (ne_of_gt (mul_pos_of_neg_of_neg (sub_neg.mpr hclip) _)) zero
    rw [Real.log_mul hz.ne' (hp.1 i).ne']
    linarith
  · intro h
    suffices k : kl q (candidate p r x) - kl q (proj S p q z) -
        kl (proj S p q z) (candidate p r x) = 0 by linarith
    apply pos.mpr
    intro i _
    by_cases hi : i ∈ S
    · rw [proj, if_pos hi]
      rcases lt_or_ge (q i) (z*p i) with hclip | hv
      · rw [max_eq_left hclip.le, candidate_formula, h i hi hclip, add_zero,
          Real.log_mul hz.ne' (hp.1 i).ne', Real.log_mul hx.ne' (hp.1 i).ne']
        ring
      · rw [max_eq_right hv, sub_self, zero_mul]
    · rw [proj, if_neg hi, candidate_formula, hr.2 i hi, mul_zero, add_zero,
        Real.log_mul hz.ne' (hp.1 i).ne', Real.log_mul hx.ne' (hp.1 i).ne']
      ring

/-- The likelihood ratio q/v has expectation one under the native law. -/
theorem native_ratio (hp : Full p) (hq : Full q) (hz : 0 < z)
    (hn : (∑ i, proj S p q z i) = 1) :
    ∑ i, (q i / proj S p q z i) * p i = 1 := by
  have diff : ∀ i, q i - proj S p q z i =
      z * ((q i / proj S p q z i) * p i - p i) := by
    intro i
    have residual : proj S p q z i = q i ∨ proj S p q z i = z*p i := by
      by_cases hi : i ∈ S
      · rw [proj, if_pos hi]
        exact (max_choice _ _).symm
      · exact Or.inr (if_neg hi)
    rcases residual with he | he
    · rw [he, div_self (hq.1 i).ne', one_mul, sub_self, sub_self, mul_zero]
    · rw [he, mul_sub, mul_left_comm z _ (p i), div_mul_cancel₀ _ (mul_pos hz (hp.1 i)).ne']
  have e := sum_congr (s₁ := univ) rfl (fun i _ => diff i)
  rw [sum_sub_distrib, hq.2, hn, sub_self, ← mul_sum, sum_sub_distrib, hp.2] at e
  exact sub_eq_zero.mp ((mul_eq_zero.mp e.symm).resolve_left hz.ne')

/-- The same likelihood ratio has expectation at most one under any mixture. -/
theorem mixture_ratio (hp : Full p) (hq : Full q) (hz : 0 < z)
    (hn : (∑ i, proj S p q z i) = 1) (hr : Supported S r) (hx1 : x ≤ 1) :
    ∑ i, (q i / proj S p q z i) * candidate p r x i ≤ 1 := by
  have c : ∑ i, (q i / proj S p q z i) * r i ≤ 1 := by
    apply le_trans _ hr.1.2.le
    apply sum_le_sum
    intro i _
    by_cases hi : i ∈ S
    · apply mul_le_of_le_one_left (hr.1.1 i)
      apply (div_le_one ((proj_full hp hz hn).1 i)).mpr
      rw [proj, if_pos hi]
      exact le_max_right _ _
    · simp [hr.2 i hi]
  simp only [candidate_formula, mul_add, mul_left_comm _ x, mul_left_comm _ (1-x),
    sum_add_distrib, ← mul_sum, native_ratio hp hq hz hn]
  linarith only [mul_le_mul_of_nonneg_left c (sub_nonneg.mpr hx1)]

#print axioms law_of_full
#print axioms kl_properties
#print axioms three_point
#print axioms valid_copy
#print axioms candidate_formula
#print axioms candidate_lower
#print axioms candidate_full
#print axioms outside_exists
#print axioms retained_positive
#print axioms proj_lower
#print axioms proj_full
#print axioms proj_feasible
#print axioms centered_prod
#print axioms pythagorean
#print axioms optimal_unique
#print axioms total_continuous
#print axioms total_strict
#print axioms root_exists_unique
#print axioms normalize_iff_crossing
#print axioms proj_tv
#print axioms tv_min
#print axioms joint_projection
#print axioms pythagorean_tight
#print axioms native_ratio
#print axioms mixture_ratio
end
end MixtureKL
