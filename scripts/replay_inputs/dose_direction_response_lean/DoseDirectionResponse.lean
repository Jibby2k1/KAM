import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Real.Sqrt
import Mathlib.Topology.MetricSpace.Pseudo.Defs
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.DoseDirectionResponse

/-- Balanced main effect of direction zero instead of direction one. -/
noncomputable def directionEffect (m00 m01 m10 m11 : ℝ) : ℝ :=
  (m00 - m01 + m10 - m11) / 2

/-- Balanced main effect of recipient zero instead of recipient one. -/
noncomputable def recipientEffect (m00 m01 m10 m11 : ℝ) : ℝ :=
  (m00 - m10 + m01 - m11) / 2

theorem diagonal_difference_sum (m00 m01 m10 m11 : ℝ) :
    m00 - m11 = directionEffect m00 m01 m10 m11 + recipientEffect m00 m01 m10 m11 := by
  unfold directionEffect recipientEffect
  ring

theorem direction_recovers_from_cross_difference (f00 f01 f10 f11 stock0 stock1 : ℝ) :
    directionEffect (f00 - stock0) (f01 - stock0) (f10 - stock1) (f11 - stock1) =
      (f00 - f11 + (f10 - f01)) / 2 := by
  unfold directionEffect
  ring

theorem diagonal_alone_no_direction_constraint (m00 m11 wanted : ℝ) :
    ∃ m01 m10, directionEffect m00 m01 m10 m11 = wanted := by
  refine ⟨0, 2*wanted-(m00-m11), ?_⟩
  unfold directionEffect
  ring

section FiniteExtension

variable {X I : Type*} [PseudoMetricSpace X] [Fintype I] [Nonempty I]

noncomputable def lower (state : I → X) (score : I → ℝ) (L : ℝ) (x : X) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun i => score i - L * dist x (state i))

noncomputable def upper (state : I → X) (score : I → ℝ) (L : ℝ) (x : X) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (fun i => score i + L * dist x (state i))

theorem point_interval_iff (state : I → X) (score : I → ℝ) (L : ℝ) (x : X) (r : ℝ) :
    (lower state score L x ≤ r ∧ r ≤ upper state score L x) ↔
      ∀ i, |r - score i| ≤ L * dist x (state i) := by
  unfold lower upper
  rw [Finset.sup'_le_iff, Finset.le_inf'_iff]
  simp only [Finset.mem_univ, true_implies]
  constructor
  · intro ⟨lo, hi⟩ i
    exact abs_sub_le_iff.2 ⟨by linarith [hi i], by linarith [lo i]⟩
  · intro known
    constructor <;> intro i
    · linarith [(abs_sub_le_iff.1 (known i)).2]
    · linarith [(abs_sub_le_iff.1 (known i)).1]

theorem upper_lipschitz (state : I → X) (score : I → ℝ) (L : ℝ) (hL : 0 ≤ L) (x y : X) :
    |upper state score L x - upper state score L y| ≤ L * dist x y := by
  have side (x y : X) : upper state score L x - upper state score L y ≤ L * dist x y := by
    obtain ⟨i, hi, eq⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
      (fun i => score i + L * dist y (state i))
    have hu : upper state score L x ≤ score i + L * dist x (state i) :=
      Finset.inf'_le _ hi
    have hy : upper state score L y = score i + L * dist y (state i) := eq
    have ht := mul_le_mul_of_nonneg_left (dist_triangle x y (state i)) hL
    rw [mul_add] at ht
    linarith
  refine abs_sub_le_iff.2 ⟨side x y, ?_⟩
  rw [dist_comm]
  exact side y x

theorem upper_matches_anchors (state : I → X) (score : I → ℝ) (L : ℝ)
    (anchors : ∀ i j, |score i - score j| ≤ L * dist (state i) (state j)) (i : I) :
    upper state score L (state i) = score i := by
  apply le_antisymm
  · have hu : upper state score L (state i) ≤ score i + L * dist (state i) (state i) :=
      Finset.inf'_le _ (Finset.mem_univ i)
    simpa using hu
  · unfold upper
    apply Finset.le_inf'
    intro j _
    linarith [(abs_sub_le_iff.1 (anchors i j)).1]

theorem nonempty_cone_interval (state : I → X) (score : I → ℝ) (L : ℝ) (hL : 0 ≤ L)
    (anchors : ∀ i j, |score i - score j| ≤ L * dist (state i) (state j)) (x : X) :
    lower state score L x ≤ upper state score L x := by
  have valid (i : I) : |upper state score L x - score i| ≤ L * dist x (state i) := by
    rw [← upper_matches_anchors state score L anchors i]
    exact upper_lipschitz state score L hL x (state i)
  exact ((point_interval_iff state score L x _).2 valid).1

/-- A prescribed score at each missing state extends jointly from the finite anchors. -/
theorem two_point_extension (state : I → X) (score : I → ℝ) (L : ℝ) (hL : 0 ≤ L)
    (anchors : ∀ i j, |score i - score j| ≤ L * dist (state i) (state j))
    (p q : X) (u v : ℝ)
    (hp : lower state score L p ≤ u ∧ u ≤ upper state score L p)
    (hq : lower state score L q ≤ v ∧ v ≤ upper state score L q)
    (pair : |v - u| ≤ L * dist q p) :
    ∃ f : X → ℝ, (∀ x y, |f x - f y| ≤ L * dist x y) ∧
      (∀ i, f (state i) = score i) ∧ f p = u ∧ f q = v := by
  have pvalid := (point_interval_iff state score L p u).1 hp
  have qvalid := (point_interval_iff state score L q v).1 hq
  let sa : I ⊕ Bool → X := Sum.elim state (fun b => if b then q else p)
  let sy : I ⊕ Bool → ℝ := Sum.elim score (fun b => if b then v else u)
  have compatible (i j : I ⊕ Bool) : |sy i - sy j| ≤ L * dist (sa i) (sa j) := by
    rcases i with i | i <;> rcases j with j | j
    · exact anchors i j
    · cases j
      · change |score i - u| ≤ L * dist (state i) p
        rw [abs_sub_comm, dist_comm]
        exact pvalid i
      · change |score i - v| ≤ L * dist (state i) q
        rw [abs_sub_comm, dist_comm]
        exact qvalid i
    · cases i
      · exact pvalid j
      · exact qvalid j
    · cases i <;> cases j
      · simp [sa, sy]
      · change |u - v| ≤ L * dist p q
        rw [abs_sub_comm, dist_comm]
        exact pair
      · exact pair
      · simp [sa, sy]
  refine ⟨upper sa sy L, upper_lipschitz sa sy L hL, ?_, ?_, ?_⟩
  · intro i
    exact upper_matches_anchors sa sy L compatible (Sum.inl i)
  · exact upper_matches_anchors sa sy L compatible (Sum.inr false)
  · exact upper_matches_anchors sa sy L compatible (Sum.inr true)

/-- The sharp range of the missing difference under arbitrary shared Lipschitz
    continuations agreeing with the finite anchors. -/
theorem sharp_cross_difference (state : I → X) (score : I → ℝ) (L : ℝ) (hL : 0 ≤ L)
    (anchors : ∀ i j, |score i - score j| ≤ L * dist (state i) (state j))
    (p q : X) (δ : ℝ) :
    (∃ f : X → ℝ, (∀ x y, |f x - f y| ≤ L * dist x y) ∧
      (∀ i, f (state i) = score i) ∧ f q - f p = δ) ↔
    max (lower state score L q - upper state score L p) (- (L * dist q p)) ≤ δ ∧
    δ ≤ min (upper state score L q - lower state score L p) (L * dist q p) := by
  constructor
  · rintro ⟨f, lip, history, hd⟩
    have valid (x : X) : lower state score L x ≤ f x ∧ f x ≤ upper state score L x := by
      apply (point_interval_iff state score L x (f x)).2
      intro i
      rw [← history i]
      exact lip x (state i)
    have hp := valid p
    have hq := valid q
    have hbound := abs_le.1 (lip q p)
    exact ⟨max_le (by linarith [hq.1, hp.2]) (hd ▸ hbound.1),
      le_min (by linarith [hq.2, hp.1]) (hd ▸ hbound.2)⟩
  · intro ⟨lo, hi⟩
    have lop := nonempty_cone_interval state score L hL anchors p
    have loq := nonempty_cone_interval state score L hL anchors q
    have hb0 := (le_max_left _ _).trans lo
    have hb1 := hi.trans (min_le_left _ _)
    have hpq : |δ| ≤ L * dist q p := abs_le.2 ⟨(le_max_right _ _).trans lo, hi.trans (min_le_right _ _)⟩
    let u := max (lower state score L p) (lower state score L q - δ)
    have up : lower state score L p ≤ u ∧ u ≤ upper state score L p :=
      ⟨le_max_left _ _, max_le lop (by linarith)⟩
    have uq : lower state score L q ≤ u+δ ∧ u+δ ≤ upper state score L q := by
      have a : lower state score L q - δ ≤ u := le_max_right _ _
      have b : u ≤ upper state score L q - δ := max_le (by linarith) (sub_le_sub_right loq δ)
      exact ⟨by linarith, by linarith⟩
    have hpq' : |u+δ-u| ≤ L * dist q p := by
      rw [show u+δ-u = δ by ring]
      exact hpq
    obtain ⟨f, lip, old, fp, fq⟩ := two_point_extension state score L hL anchors p q u (u+δ) up uq hpq'
    exact ⟨f, lip, old, by rw [fp, fq]; ring⟩

theorem sharp_direction_main_effect (state : I → X) (score : I → ℝ) (L : ℝ) (hL : 0 ≤ L)
    (anchors : ∀ i j, |score i - score j| ≤ L * dist (state i) (state j))
    (i00 i11 : I) (p q : X) (stock0 stock1 wanted : ℝ) :
    (∃ f : X → ℝ, (∀ x y, |f x - f y| ≤ L * dist x y) ∧
      (∀ i, f (state i) = score i) ∧
      directionEffect (f (state i00) - stock0) (f p - stock0) (f q - stock1)
        (f (state i11) - stock1) = wanted) ↔
    max (lower state score L q - upper state score L p) (- (L * dist q p)) ≤
      2*wanted - (score i00 - score i11) ∧
    2*wanted - (score i00 - score i11) ≤
      min (upper state score L q - lower state score L p) (L * dist q p) := by
  rw [← sharp_cross_difference state score L hL anchors p q]
  constructor
  · rintro ⟨f, lip, old, h⟩
    rw [direction_recovers_from_cross_difference, old i00, old i11] at h
    exact ⟨f, lip, old, by linarith⟩
  · rintro ⟨f, lip, old, h⟩
    refine ⟨f, lip, old, ?_⟩
    rw [direction_recovers_from_cross_difference, old i00, old i11]
    linarith

end FiniteExtension

/-- A known Lipschitz constant bounds unequal dose on a fixed scalar ray. -/
theorem scalar_dose_mismatch (f : ℝ → ℝ) (L z r s : ℝ)
    (lip : ∀ x y, |f x - f y| ≤ L * |x-y|) :
    |(f (z+r) - f z) - (f (z+s) - f z)| ≤ L * |r-s| := by
  have h := lip (z+r) (z+s)
  rw [show (z+r) - (z+s) = r-s by ring] at h
  rw [show (f (z+r) - f z) - (f (z+s) - f z) = f (z+r)-f (z+s) by ring]
  exact h

noncomputable def rmsFirst (ε x y : ℝ) : ℝ := x / Real.sqrt (x^2 + y^2 + ε)

theorem rms_tangent_secant_exact (ε t : ℝ) (hε : 0 ≤ ε) :
    let a := Real.sqrt (1+ε)
    let b := Real.sqrt (1+t^2+ε)
    rmsFirst ε 1 t - rmsFirst ε 1 0 = -t^2/(a*b*(a+b)) := by
  simp only [rmsFirst, one_pow, zero_pow (by decide : (2 : ℕ) ≠ 0), add_zero]
  let a := Real.sqrt (1+ε)
  let b := Real.sqrt (1+t^2+ε)
  change 1/b - 1/a = -t^2/(a*b*(a+b))
  have ha : 0 < a := Real.sqrt_pos.2 (by linarith)
  have hb : 0 < b := Real.sqrt_pos.2 (by nlinarith [sq_nonneg t])
  have ha2 : a^2 = 1+ε := Real.sq_sqrt (by linarith)
  have hb2 : b^2 = 1+t^2+ε := Real.sq_sqrt (by nlinarith [sq_nonneg t])
  have hab : a+b ≠ 0 := (add_pos ha hb).ne'
  calc
    _ = (a-b)/(a*b) := by field_simp [ha.ne',hb.ne']
    _ = _ := by
      have factor : -t^2 = (a-b)*(a+b) := by nlinarith only [ha2,hb2]
      rw [factor]
      field_simp [ha.ne',hb.ne',hab]

/-- At opposite unit recipients a common tangent edit has equal norm, equal
    radial pairing, and opposite finite first-coordinate readout changes. -/
theorem equal_tangent_rms_opposite (ε t : ℝ) (hε : 0 ≤ ε) (ht : t ≠ 0) :
    rmsFirst ε 1 t - rmsFirst ε 1 0 < 0 ∧
    0 < rmsFirst ε (-1) t - rmsFirst ε (-1) 0 ∧
    rmsFirst ε 1 t - rmsFirst ε 1 0 = -(rmsFirst ε (-1) t - rmsFirst ε (-1) 0) := by
  have hbase : 0 < 1 + ε := by linarith
  have hroot := Real.sqrt_lt_sqrt hbase.le (show 1+ε < 1+t^2+ε by nlinarith [sq_pos_of_ne_zero ht])
  have h := one_div_lt_one_div_of_lt (Real.sqrt_pos.2 hbase) hroot
  simp only [rmsFirst, one_pow, neg_sq, zero_pow (by decide : (2 : ℕ) ≠ 0), add_zero, neg_div]
  constructor
  · exact sub_neg.mpr h
  · constructor <;> linarith

end KAM.DoseDirectionResponse
