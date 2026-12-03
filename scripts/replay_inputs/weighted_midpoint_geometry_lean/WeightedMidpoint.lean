import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Data.Finset.Powerset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Finite weighted midpoint rounding, exact upper-marginal realizations and variance. -/
namespace WeightedMidpoint
open Finset Set
open scoped BigOperators

/-- A mean-preserving weighted stencil cancels every affine map, independent of dependence. -/
theorem affine_mean {I E : Type*} [AddCommGroup E] [Module ℝ E]
    (s : Finset I) (w : I → ℝ) (x : I → E) (m : E) (L : E →ₗ[ℝ] ℝ) (b : ℝ)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i • x i = m) :
    ∑ i ∈ s, w i * (L (x i) + b) = L m + b := by
  have hl : (∑ i ∈ s, w i * L (x i)) = L m := by
    rw [← hm, map_sum]
    apply sum_congr rfl
    intro i _
    simp [smul_eq_mul]
  simp_rw [mul_add, sum_add_distrib, ← sum_mul, hw, one_mul, hl]

private theorem scalar_square_split (l u m x : ℝ) :
    (x - m)^2 = (m - l) * (u - m) + (l + u - 2*m) * (x - m) + (x - l) * (x - u) := by
  ring

/-- Exact decomposition into bracket variance and an excess paid outside the bracket. -/
theorem scalar_variance_split {I : Type*}
    (s : Finset I) (w x : I → ℝ) (l u m : ℝ)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i * x i = m) :
    ∑ i ∈ s, w i * (x i - m)^2 =
      (m - l) * (u - m) + ∑ i ∈ s, w i * ((x i - l) * (x i - u)) := by
  have hm' : ∑ i ∈ s, w i * (x i - m) = 0 := by
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hm, hw, one_mul, sub_self]
  calc
    _ = ∑ i ∈ s, (w i * ((m - l) * (u - m)) +
        (l + u - 2*m) * (w i * (x i - m)) + w i * ((x i - l) * (x i - u))) := by
      apply sum_congr rfl
      intro i _
      rw [scalar_square_split l u m (x i)]
      ring
    _ = _ := by
      simp_rw [sum_add_distrib, ← sum_mul, ← mul_sum, hw, hm', one_mul, mul_zero, add_zero]

private theorem gap_penalty_nonnegative {I : Type*} {s : Finset I} {w x : I → ℝ} {l u : ℝ}
    (hlu : l ≤ u) (hw : ∀ i ∈ s, 0 ≤ w i)
    (hg : ∀ i ∈ s, 0 < w i → x i ≤ l ∨ u ≤ x i) :
    ∀ i ∈ s, 0 ≤ w i * ((x i - l) * (x i - u)) := by
  intro i hi
  rcases (hw i hi).eq_or_lt with he | hp
  · simp [← he]
  apply mul_nonneg hp.le
  rcases hg i hi hp with hl | hu
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hl) (sub_nonpos.mpr (hl.trans hlu))
  · exact mul_nonneg (sub_nonneg.mpr (hlu.trans hu)) (sub_nonneg.mpr hu)

/-- Support outside the open bracket cannot beat the adjacent-endpoint distribution. -/
theorem scalar_variance_minimum {I : Type*}
    (s : Finset I) (w x : I → ℝ) (l u m : ℝ) (hlu : l ≤ u)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i * x i = m)
    (hp : ∀ i ∈ s, 0 ≤ w i) (hg : ∀ i ∈ s, 0 < w i → x i ≤ l ∨ u ≤ x i) :
    (m - l) * (u - m) ≤ ∑ i ∈ s, w i * (x i - m)^2 := by
  rw [scalar_variance_split s w x l u m hw hm]
  exact le_add_of_nonneg_right (sum_nonneg (gap_penalty_nonnegative hlu hp hg))

/-- Equality occurs exactly when every positive-weight value is one of the two endpoints. -/
theorem scalar_variance_equality {I : Type*}
    (s : Finset I) (w x : I → ℝ) (l u m : ℝ) (hlu : l ≤ u)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i * x i = m)
    (hp : ∀ i ∈ s, 0 ≤ w i) (hg : ∀ i ∈ s, 0 < w i → x i ≤ l ∨ u ≤ x i) :
    (∑ i ∈ s, w i * (x i - m)^2) = (m - l) * (u - m) ↔
      ∀ i ∈ s, 0 < w i → x i = l ∨ x i = u := by
  rw [scalar_variance_split s w x l u m hw hm, add_eq_left,
    sum_eq_zero_iff_of_nonneg (gap_penalty_nonnegative hlu hp hg)]
  constructor
  · intro hz i hi hpos
    have hprod := (mul_eq_zero.mp (hz i hi)).resolve_left hpos.ne'
    simpa only [mul_eq_zero, sub_eq_zero] using hprod
  · intro hb i hi
    rcases (hp i hi).eq_or_lt with hz | hpos
    · simp [← hz]
    rcases hb i hi hpos with hl | hu
    · simp [hl]
    · simp [hu]

/-- Exact Euclidean squared-radius bound, written as a finite coordinate sum. -/
theorem coordinate_variance_minimum {I C : Type*}
    (s : Finset I) (coords : Finset C) (w : I → ℝ) (x : I → C → ℝ) (l u m : C → ℝ)
    (hlu : ∀ c ∈ coords, l c ≤ u c) (hw : ∑ i ∈ s, w i = 1)
    (hm : ∀ c ∈ coords, ∑ i ∈ s, w i * x i c = m c)
    (hp : ∀ i ∈ s, 0 ≤ w i)
    (hg : ∀ c ∈ coords, ∀ i ∈ s, 0 < w i → x i c ≤ l c ∨ u c ≤ x i c) :
    (∑ c ∈ coords, (m c - l c) * (u c - m c)) ≤
      ∑ i ∈ s, w i * (∑ c ∈ coords, (x i c - m c)^2) := by
  simp_rw [mul_sum]
  rw [sum_comm]
  exact sum_le_sum fun c hc =>
    scalar_variance_minimum s w (fun i => x i c) (l c) (u c) (m c)
      (hlu c hc) hw (hm c hc) hp (hg c hc)

/-- The coordinate bound is attained when every positive-weight coordinate uses its endpoints. -/
theorem coordinate_variance_equality {I C : Type*}
    (s : Finset I) (coords : Finset C) (w : I → ℝ) (x : I → C → ℝ) (l u m : C → ℝ)
    (hlu : ∀ c ∈ coords, l c ≤ u c) (hw : ∑ i ∈ s, w i = 1)
    (hm : ∀ c ∈ coords, ∑ i ∈ s, w i * x i c = m c)
    (hp : ∀ i ∈ s, 0 ≤ w i)
    (hb : ∀ c ∈ coords, ∀ i ∈ s, 0 < w i → x i c = l c ∨ x i c = u c) :
    (∑ i ∈ s, w i * (∑ c ∈ coords, (x i c - m c)^2)) =
      ∑ c ∈ coords, (m c - l c) * (u c - m c) := by
  simp_rw [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro c hc
  have hg : ∀ i ∈ s, 0 < w i → x i c ≤ l c ∨ u c ≤ x i c := by
    intro i hi hpos
    rcases hb c hc i hi hpos with h | h
    · exact Or.inl h.le
    · exact Or.inr h.ge
  exact (scalar_variance_equality s w (fun i => x i c) (l c) (u c) (m c)
    (hlu c hc) hw (hm c hc) hp hg).mpr (hb c hc)

noncomputable def thresholdWeight (a : ℕ → ℝ) (i : ℕ) := a (i + 1) - a i

private theorem threshold_prefix (a : ℕ → ℝ) (n j : ℕ) (hj : j ≤ n) :
    (∑ i ∈ range n, if i < j then thresholdWeight a i else 0) = a j - a 0 := by
  have hsub : range j ⊆ range n := range_mono hj
  calc
    _ = ∑ i ∈ range j, (if i < j then thresholdWeight a i else 0) := by
      symm
      apply sum_subset hsub
      intro i _ hi
      simp [mem_range.not.mp hi]
    _ = ∑ i ∈ range j, thresholdWeight a i := by
      apply sum_congr rfl
      intro i hi
      simp [mem_range.mp hi]
    _ = _ := by simpa [thresholdWeight] using (sum_range_sub a j)

/-- One row per interval between consecutive breakpoints realizes every breakpoint probability. -/
theorem shared_threshold {C : Type*} (a : ℕ → ℝ) (n : ℕ) (j : C → ℕ) (p : C → ℝ)
    (h0 : a 0 = 0) (h1 : a n = 1) (hmono : Monotone a)
    (hj : ∀ c, j c ≤ n) (hmatch : ∀ c, a (j c) = p c) :
    (∀ i ∈ range n, 0 ≤ thresholdWeight a i) ∧
    (∑ i ∈ range n, thresholdWeight a i) = 1 ∧
    ∀ c, (∑ i ∈ range n, if i < j c then thresholdWeight a i else 0) = p c := by
  refine ⟨fun i _ => sub_nonneg.mpr (hmono (Nat.le_succ i)), ?_, ?_⟩
  · simpa only [h0, h1, sub_zero, thresholdWeight] using (sum_range_sub a n)
  · intro c
    rw [threshold_prefix a n (j c) (hj c), h0, sub_zero, hmatch]

/-- Converting an upper-word marginal to the expectation of the bracket value. -/
theorem bracket_mean_from_marginal {I : Type*} (s : Finset I) (w : I → ℝ) (upper : I → Bool)
    (l u p : ℝ) (hw : ∑ i ∈ s, w i = 1)
    (hp : ∑ i ∈ s, (if upper i then w i else 0) = p) :
    ∑ i ∈ s, w i * (if upper i then u else l) = l + p * (u - l) := by
  calc
    _ = ∑ i ∈ s, (w i * l + (if upper i then w i else 0) * (u - l)) := by
      apply sum_congr rfl
      intro i _
      cases upper i
      · simp
      · simp
        ring
    _ = _ := by rw [sum_add_distrib, ← sum_mul, ← sum_mul, hw, hp, one_mul]

/-- All integer values below 2^b are subset sums of the b elementary powers of two. -/
theorem binary_subset {n : ℕ} (b : ℕ) (hn : n < 2^b) :
    ∃ t ⊆ range b, (∑ i ∈ t, (2 : ℕ)^i) = n := by
  induction b generalizing n with
  | zero =>
    have hzero : n = 0 := by simpa using hn
    exact ⟨∅, empty_subset _, by simp [hzero]⟩
  | succ b ih =>
    have hsub : range b ⊆ range (b + 1) := range_mono (Nat.le_succ b)
    by_cases h : n < 2^b
    · obtain ⟨t, ht, he⟩ := ih h
      exact ⟨t, ht.trans hsub, he⟩
    · have hn' : n - 2^b < 2^b := by
        rw [pow_succ] at hn
        omega
      obtain ⟨t, ht, he⟩ := ih hn'
      have hnot : b ∉ t := fun hb => (Nat.lt_irrefl b) (mem_range.mp (ht hb))
      refine ⟨insert b t, insert_subset (mem_range.mpr (Nat.lt_succ_self _)) (ht.trans hsub), ?_⟩
      rw [sum_insert hnot, he]
      omega

private theorem nat_binary_sum (b : ℕ) : (∑ i ∈ range b, (2 : ℕ)^i) = 2^b - 1 := by
  induction b with
  | zero => simp
  | succ b ih =>
    rw [sum_range_succ, ih, pow_succ]
    have : 1 ≤ (2 : ℕ)^b := Nat.one_le_pow b 2 (by decide)
    omega

noncomputable def binaryMass (b i : ℕ) : ℝ :=
  (if i = b then 1 else (2 : ℝ)^i) / (2 : ℝ)^b

/-- The b binary weights plus a final unit share realize all proper dyadic marginals. -/
theorem binary_common_weights (b : ℕ) :
    (∀ i ∈ range (b+1), 0 < binaryMass b i) ∧
    (∑ i ∈ range (b+1), binaryMass b i) = 1 ∧
    ∀ n < (2 : ℕ)^b, ∃ t ⊆ range (b+1),
      (∑ i ∈ t, binaryMass b i) = (n : ℝ) / (2 : ℝ)^b := by
  have hden : (0 : ℝ) < (2 : ℝ)^b := by positivity
  have hprefix (t : Finset ℕ) (ht : t ⊆ range b) :
      (∑ i ∈ t, binaryMass b i) = (∑ i ∈ t, (2 : ℝ)^i) / (2 : ℝ)^b := by
    rw [div_eq_mul_inv, sum_mul]
    apply sum_congr rfl
    intro i hi
    simp [binaryMass, ne_of_lt (mem_range.mp (ht hi)), div_eq_mul_inv]
  refine ⟨?_, ?_, ?_⟩
  · intro i _
    unfold binaryMass
    apply div_pos _ hden
    split <;> positivity
  · rw [sum_range_succ, hprefix (range b) (fun _ h => h)]
    have hsum : (∑ i ∈ range b, (2 : ℝ)^i) = (2 : ℝ)^b - 1 := by
      have he : (∑ i ∈ range b, (2 : ℝ)^i) + 1 = (2 : ℝ)^b := by
        exact_mod_cast (show (∑ i ∈ range b, (2 : ℕ)^i) + 1 = (2 : ℕ)^b by
          rw [nat_binary_sum]
          exact Nat.sub_add_cancel (Nat.one_le_pow b 2 (by decide)))
      linarith
    rw [hsum]
    simp only [binaryMass, if_true, ← add_div, sub_add_cancel, div_self hden.ne']
  · intro n hn
    obtain ⟨t, ht, he⟩ := binary_subset b hn
    refine ⟨t, ht.trans (range_mono (Nat.le_succ _)), ?_⟩
    rw [hprefix t ht]
    congr 1
    exact_mod_cast he

/-- k distinct proper upper marginals require at least k distinct proper subset sums. -/
theorem distinct_marginals_support {I : Type*} [DecidableEq I] (s : Finset I) (w : I → ℝ)
    (p : Finset ℝ) (hw : ∑ i ∈ s, w i = 1)
    (hp : ∀ v ∈ p, 0 < v ∧ v < 1)
    (hrep : ∀ v ∈ p, ∃ t ⊆ s, (∑ i ∈ t, w i) = v) :
    p.card ≤ 2^s.card - 2 := by
  classical
  have hs : s ≠ ∅ := by
    intro he
    simp [he] at hw
  let proper := ((s.powerset.erase ∅).erase s)
  let f : Finset I → ℝ := fun t => ∑ i ∈ t, w i
  have hsub : p ⊆ proper.image f := by
    intro v hv
    obtain ⟨t, ht, he⟩ := hrep v hv
    apply mem_image.mpr
    refine ⟨t, ?_, he⟩
    have hne0 : t ≠ ∅ := by
      intro hh
      simp only [hh, sum_empty] at he
      exact (hp v hv).1.ne' he.symm
    have hne1 : t ≠ s := by
      intro hh
      rw [hh, hw] at he
      exact (hp v hv).2.ne he.symm
    exact mem_erase.mpr ⟨hne1, mem_erase.mpr ⟨hne0, mem_powerset.mpr ht⟩⟩
  have hc : proper.card = 2^s.card - 2 := by
    dsimp [proper]
    rw [card_erase_of_mem (mem_erase.mpr ⟨hs, mem_powerset_self _⟩),
      card_erase_of_mem (mem_powerset.mpr (empty_subset _)), card_powerset]
    omega
  exact (card_le_card hsub).trans (card_image_le.trans_eq hc)

/-- For all proper b-bit dyadics the common b+1 support upper is sharp when b is positive. -/
theorem universal_dyadic_support_lower {I : Type*} [DecidableEq I]
    (s : Finset I) (w : I → ℝ) (b : ℕ) (hb : 0 < b) (hw : ∑ i ∈ s, w i = 1)
    (hrep : ∀ n : ℕ, 0 < n → n < 2^b →
      ∃ t ⊆ s, (∑ i ∈ t, w i) = (n : ℝ) / (2 : ℝ)^b) :
    b+1 ≤ s.card := by
  classical
  let S := (range (2^b)).erase 0
  let ratio : ℕ → ℝ := fun n => (n : ℝ) / (2 : ℝ)^b
  have hden : (0 : ℝ) < (2 : ℝ)^b := by positivity
  have hI : Function.Injective ratio := by
    intro a c hac
    dsimp [ratio] at hac
    have hn := (div_left_inj' hden.ne').mp hac
    exact_mod_cast hn
  have hm (p : ℝ) (hp : p ∈ S.image ratio) :
      ∃ n : ℕ, 0 < n ∧ n < 2^b ∧ ratio n = p := by
    obtain ⟨n, hn, he⟩ := mem_image.mp hp
    refine ⟨n, Nat.pos_of_ne_zero (mem_erase.mp hn).1, mem_range.mp (mem_erase.mp hn).2, he⟩
  have hproper : ∀ p ∈ S.image ratio, 0 < p ∧ p < 1 := by
    intro p hp
    obtain ⟨n, hn0, hnb, rfl⟩ := hm p hp
    unfold ratio
    refine ⟨div_pos (by exact_mod_cast hn0) hden, (div_lt_one hden).mpr ?_⟩
    exact_mod_cast hnb
  have hfit : ∀ p ∈ S.image ratio, ∃ t ⊆ s, ∑ i ∈ t, w i = p := by
    intro p hp
    obtain ⟨n, hn0, hnb, rfl⟩ := hm p hp
    exact hrep n hn0 hnb
  have hcount := distinct_marginals_support s w (S.image ratio) hw hproper hfit
  have hS : S.card = 2^b - 1 := by
    dsimp [S]
    rw [card_erase_of_mem (mem_range.mpr (by positivity)), card_range]
  rw [Finset.card_image_of_injective S hI, hS] at hcount
  by_contra! hsmall
  have hle : (2 : ℕ)^s.card ≤ 2^b := Nat.pow_le_pow_right (show 0 < (2 : ℕ) by decide) (by omega)
  have htwo : 2 ≤ (2 : ℕ)^b := Nat.pow_le_pow_right (show 0 < (2 : ℕ) by decide) hb
  omega

/-- Uniform weights permit only multiples of the reciprocal support size. -/
theorem uniform_weight_grid {I : Type*} [DecidableEq I] (s t : Finset I) (ht : t ⊆ s) :
    (∑ _i ∈ t, (1 : ℝ) / s.card) = (t.card : ℝ) / s.card ∧ t.card ≤ s.card := by
  constructor
  · rw [sum_const, nsmul_eq_mul]
    ring
  · exact card_le_card ht

/-- One BF16-scale bracket has a quarter-upper optimal mean and nonzero excess away from endpoints. -/
theorem quarter_bracket_example :
    (3/4 : ℝ)*1 + (1/4)*(129/128) = 513/512 ∧
    (3/4 : ℝ)*(1 - 513/512)^2 + (1/4)*(129/128 - 513/512)^2 = 3/262144 := by
  norm_num

end WeightedMidpoint
