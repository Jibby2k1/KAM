import Mathlib.Analysis.InnerProductSpace.Continuous
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Topology.Order.Lattice
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.FieldSimp

/-! Moment matching for a finite exponential-family readout, in cleaned coordinates. -/
namespace KAM.ValueSpanMoment

open scoped BigOperators InnerProductSpace

variable {I E : Type*} [Fintype I] [Nonempty I] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def logits (o : I → ℝ) (k : I → E) (θ : E) (i : I) : ℝ :=
  o i + ⟪k i, θ⟫_ℝ

noncomputable def partition (o : I → ℝ) (k : I → E) (θ : E) : ℝ :=
  ∑ i, Real.exp (logits o k θ i)

noncomputable def potential (o : I → ℝ) (k : I → E) (θ : E) : ℝ :=
  Real.log (partition o k θ)

noncomputable def weights (o : I → ℝ) (k : I → E) (θ : E) (i : I) : ℝ :=
  Real.exp (logits o k θ i) / partition o k θ

theorem partition_pos (o : I → ℝ) (k : I → E) (θ : E) : 0 < partition o k θ :=
  Finset.sum_pos (fun i _ => Real.exp_pos (logits o k θ i)) Finset.univ_nonempty

theorem weights_normalized (o : I → ℝ) (k : I → E) (θ : E) :
    ∑ i, weights o k θ i = 1 := by
  simp only [weights, ← Finset.sum_div]
  change partition o k θ / partition o k θ = _
  exact div_self (ne_of_gt (partition_pos o k θ))

omit [Nonempty I] in
/-- Positive centering and a nonzero directional score force a positive score. -/
theorem positive_support (p : I → ℝ) (z : I → ℝ)
    (hp : ∀ i, 0 < p i) (zero : ∑ i, p i * z i = 0) (nonzero : ∃ i, z i ≠ 0) :
    ∃ i, 0 < z i := by
  by_contra! negative
  obtain ⟨i, hi⟩ := nonzero
  have h : 0 < ∑ j, p j * (-z j) := by
    refine Finset.sum_pos' (fun j _ => mul_nonneg (hp j).le (neg_nonneg.mpr (negative j))) ?_
    exact ⟨i, Finset.mem_univ i, mul_pos (hp i) (neg_pos.mpr ((negative i).lt_of_ne hi))⟩
  simp only [mul_neg, Finset.sum_neg_distrib, zero, neg_zero] at h
  exact (lt_irrefl 0) h

private noncomputable def support (k : I → E) (u : E) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun i => ⟪k i, u⟫_ℝ)

private theorem support_continuous (k : I → E) : Continuous (support k) := by
  have h : support k = Finset.univ.sup' Finset.univ_nonempty (fun i u => ⟪k i, u⟫_ℝ) := by
    funext u
    simp [support, Finset.sup'_apply]
  rw [h]
  exact Continuous.finset_sup' Finset.univ_nonempty (fun i _ => by fun_prop)

/-- Compactness gives a positive uniform support radius in the cleaned space. -/
theorem uniform_positive_support [ProperSpace E] [Nontrivial E]
    (p : I → ℝ) (k : I → E) (hp : ∀ i, 0 < p i)
    (centered : ∀ u, ∑ i, p i * ⟪k i, u⟫_ℝ = 0)
    (separation : ∀ u : E, u ≠ 0 → ∃ i, ⟪k i, u⟫_ℝ ≠ 0) :
    ∃ c : ℝ, 0 < c ∧ ∀ u : E, ‖u‖ = 1 → ∃ i, c ≤ ⟪k i, u⟫_ℝ := by
  obtain ⟨v, hv⟩ := exists_norm_eq E (show 0 ≤ (1 : ℝ) by norm_num)
  have hs : (Metric.sphere (0 : E) 1).Nonempty :=
    ⟨v, by simpa only [Metric.mem_sphere, dist_zero_right] using hv⟩
  obtain ⟨v₀, hv₀, minimum⟩ :=
    (isCompact_sphere (0 : E) 1).exists_isMinOn hs (support_continuous k).continuousOn
  have hvne : v₀ ≠ 0 := by
    have hn : ‖v₀‖ = 1 := by simpa only [Metric.mem_sphere, dist_zero_right] using hv₀
    intro bad
    simp [bad] at hn
  obtain ⟨j, hj⟩ := positive_support p _ hp (centered v₀) (separation v₀ hvne)
  have hmax : ⟪k j, v₀⟫_ℝ ≤ support k v₀ :=
    Finset.le_sup' (fun i => ⟪k i, v₀⟫_ℝ) (Finset.mem_univ j)
  refine ⟨support k v₀, hj.trans_le hmax, ?_⟩
  intro u hu
  have hmem : u ∈ Metric.sphere (0 : E) 1 := by
    simpa only [Metric.mem_sphere, dist_zero_right] using hu
  obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun i => ⟪k i, u⟫_ℝ)
  exact ⟨i, (minimum hmem).trans_eq hi⟩

/-- Uniform support on the sphere gives a global linear lower bound on the potential. -/
theorem potential_norm_lower_bound (o : I → ℝ) (k : I → E) {c b : ℝ}
    (lower : ∀ i, b ≤ o i) (support_radius : ∀ u : E, ‖u‖ = 1 → ∃ i, c ≤ ⟪k i, u⟫_ℝ) :
    ∀ θ, b + c * ‖θ‖ ≤ potential o k θ := by
  have single (θ : E) (i : I) : logits o k θ i ≤ potential o k θ := by
    have h : Real.exp (logits o k θ i) ≤ partition o k θ :=
      Finset.single_le_sum (fun j _ => (Real.exp_pos (logits o k θ j)).le) (Finset.mem_univ i)
    simpa only [potential, Real.log_exp] using Real.log_le_log (Real.exp_pos _) h
  intro θ
  by_cases hθ : θ = 0
  · subst θ
    obtain ⟨i⟩ := (inferInstance : Nonempty I)
    simpa [logits] using (lower i).trans (by simpa [logits] using single 0 i)
  have hn : 0 < ‖θ‖ := norm_pos_iff.mpr hθ
  let u := ‖θ‖⁻¹ • θ
  have hu : ‖u‖ = 1 := by
    dsimp [u]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hn), inv_mul_cancel₀ (ne_of_gt hn)]
  obtain ⟨i, hi⟩ := support_radius u hu
  have hscale : ‖θ‖ • u = θ := by
    dsimp [u]
    rw [smul_smul, mul_inv_cancel₀ (ne_of_gt hn), one_smul]
  have score : c * ‖θ‖ ≤ ⟪k i, θ⟫_ℝ := by
    calc
      c * ‖θ‖ = ‖θ‖ * c := mul_comm _ _
      _ ≤ ‖θ‖ * ⟪k i, u⟫_ℝ := mul_le_mul_of_nonneg_left hi hn.le
      _ = ⟪k i, θ⟫_ℝ := by rw [← real_inner_smul_right, hscale]
  exact (add_le_add (lower i) score).trans (single θ i)

private theorem continuous_potential (o : I → ℝ) (k : I → E) :
    Continuous (potential o k) := by
  have hcont : Continuous (partition o k) := by
    unfold partition logits
    fun_prop
  exact continuous_iff_continuousAt.2 fun θ => hcont.continuousAt.log (ne_of_gt (partition_pos o k θ))

/-- The centered partition achieves its minimum on a compact closed ball. -/
theorem potential_has_minimum [ProperSpace E] [Nontrivial E]
    (p o : I → ℝ) (k : I → E) (hp : ∀ i, 0 < p i)
    (centered : ∀ u, ∑ i, p i * ⟪k i, u⟫_ℝ = 0)
    (separation : ∀ u : E, u ≠ 0 → ∃ i, ⟪k i, u⟫_ℝ ≠ 0) :
    ∃ θ : E, ∀ η, potential o k θ ≤ potential o k η := by
  let b := Finset.univ.inf' Finset.univ_nonempty o
  have hb (i : I) : b ≤ o i := Finset.inf'_le o (Finset.mem_univ i)
  obtain ⟨c, hc, radius⟩ := uniform_positive_support p k hp centered separation
  have lower := potential_norm_lower_bound o k hb radius
  let r := (|potential o k 0 - b| + 1) / c
  have hr : 0 < r := div_pos (by positivity) hc
  have hz : (0 : E) ∈ Metric.closedBall 0 r := by
    simpa only [Metric.mem_closedBall, dist_self] using hr.le
  obtain ⟨θ, hθ, minimal⟩ :=
    (isCompact_closedBall (0 : E) r).exists_isMinOn ⟨0, hz⟩ (continuous_potential o k).continuousOn
  refine ⟨θ, fun η => ?_⟩
  by_cases inside : η ∈ Metric.closedBall 0 r
  · exact minimal inside
  have outside : r < ‖η‖ := by
    simpa only [Metric.mem_closedBall, dist_zero_right, not_le] using inside
  have scaled := mul_lt_mul_of_pos_left outside hc
  have eq : c * r = |potential o k 0 - b| + 1 := by
    dsimp [r]
    field_simp
  have out : potential o k 0 < potential o k η := by
    have abs := le_abs_self (potential o k 0 - b)
    have normLower := lower η
    linarith
  exact (minimal hz).trans out.le

omit [Nonempty I] in
private theorem partition_derivative_on_line (o : I → ℝ) (k : I → E) (θ u : E) :
    HasDerivAt (fun t : ℝ => partition o k (θ + t • u))
      (∑ i, Real.exp (logits o k θ i) * ⟪k i, u⟫_ℝ) 0 := by
  unfold partition
  apply HasDerivAt.fun_sum
  intro i _
  have hid : HasDerivAt (fun t : ℝ => logits o k θ i + t * ⟪k i, u⟫_ℝ) ⟪k i, u⟫_ℝ 0 := by
    simpa only [one_mul] using ((hasDerivAt_id (0 : ℝ)).mul_const ⟪k i, u⟫_ℝ).const_add (logits o k θ i)
  have hE := (Real.hasDerivAt_exp _).comp 0 hid
  simpa [logits, inner_add_right, real_inner_smul_right, add_assoc] using hE

/-- The directional first-order condition determines every readout moment. -/
theorem minimum_gives_centered_moment (o : I → ℝ) (k : I → E) (θ : E)
    (minimum : ∀ η, potential o k θ ≤ potential o k η) :
    ∀ u, ∑ i, weights o k θ i * ⟪k i, u⟫_ℝ = 0 := by
  intro u
  have hline : IsMinOn (fun t : ℝ => potential o k (θ + t • u)) Set.univ 0 := by
    intro t _
    simpa using minimum (θ + t • u)
  have part := partition_derivative_on_line o k θ u
  have hpositive : partition o k (θ + (0 : ℝ) • u) ≠ 0 := ne_of_gt (partition_pos o k _)
  have hderiv := part.log hpositive
  have zero := (hline.isLocalMin Filter.univ_mem).hasDerivAt_eq_zero hderiv
  simp only [zero_smul, add_zero] at zero
  unfold weights
  rw [← zero, Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The moment equation is strictly minimizing under cleaned nondegeneracy. -/
theorem centered_moment_strict_minimum (o : I → ℝ) (k : I → E) (θ : E)
    (moment : ∀ u, ∑ i, weights o k θ i * ⟪k i, u⟫_ℝ = 0)
    (separation : ∀ u : E, u ≠ 0 → ∃ i, ⟪k i, u⟫_ℝ ≠ 0) :
    ∀ η, η ≠ θ → potential o k θ < potential o k η := by
  intro η different
  let z (i : I) := ⟪k i, η - θ⟫_ℝ
  let a (i : I) := Real.exp (logits o k θ i)
  have an (i : I) : 0 < a i := Real.exp_pos _
  have momentRatio : (∑ i, a i * z i) / partition o k θ = 0 := by
    rw [Finset.sum_div, ← moment (η - θ)]
    exact Finset.sum_congr rfl fun i _ => by unfold a z weights; ring
  have hMoment : ∑ i, a i * z i = 0 :=
    (div_eq_zero_iff.mp momentRatio).resolve_right (ne_of_gt (partition_pos o k θ))
  obtain ⟨j, hj⟩ := separation (η - θ) (sub_ne_zero.mpr different)
  have strict : (∑ i, a i * (z i + 1)) < ∑ i, a i * Real.exp (z i) := by
    apply Finset.sum_lt_sum
    · exact fun i _ => mul_le_mul_of_nonneg_left (Real.add_one_le_exp (z i)) (an i).le
    · exact ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left (Real.add_one_lt_exp hj) (an j)⟩
  have left : ∑ i, a i * (z i + 1) = partition o k θ := by
    simp only [mul_add, mul_one, Finset.sum_add_distrib, hMoment, zero_add]
    rfl
  have right : ∑ i, a i * Real.exp (z i) = partition o k η := by
    unfold partition
    apply Finset.sum_congr rfl
    intro i _
    rw [← Real.exp_add]
    congr 1
    simp [z, logits, inner_sub_right]
  exact Real.log_lt_log (partition_pos o k θ) (left ▸ right ▸ strict)

/-- Existence and uniqueness of the centered moment-matching parameter. -/
theorem exact_centered_match [ProperSpace E] [Nontrivial E]
    (p o : I → ℝ) (k : I → E) (hp : ∀ i, 0 < p i)
    (centered : ∀ u, ∑ i, p i * ⟪k i, u⟫_ℝ = 0)
    (separation : ∀ u : E, u ≠ 0 → ∃ i, ⟪k i, u⟫_ℝ ≠ 0) :
    ∃! θ : E, ∀ u, ∑ i, weights o k θ i * ⟪k i, u⟫_ℝ = 0 := by
  obtain ⟨θ, minθ⟩ := potential_has_minimum p o k hp centered separation
  refine ⟨θ, minimum_gives_centered_moment o k θ minθ, ?_⟩
  intro η matchη
  by_contra mismatch
  have reversed : θ ≠ η := Ne.symm mismatch
  exact (not_lt_of_ge (minθ η)) (centered_moment_strict_minimum o k η matchη separation θ reversed)

omit [Nonempty I] in
/-- Translating the fixed shared keys adds one common logit shift. -/
theorem weights_translate_keys (o : I → ℝ) (y : I → E) (μ θ : E) (i : I) :
    weights o (fun j => y j - μ) θ i = weights o y θ i := by
  have common (j : I) :
      Real.exp (logits o (fun j => y j - μ) θ j) =
        Real.exp (logits o y θ j) * Real.exp (-⟪μ, θ⟫_ℝ) := by
    rw [← Real.exp_add]
    congr 1
    unfold logits
    rw [inner_sub_left]
    ring
  unfold weights partition
  simp only [common, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero _)

omit [Nonempty I] in
/-- For normalized weights the centered scalar constraints are exactly the vector moment. -/
theorem normalized_centered_moment_iff (p : I → ℝ) (y : I → E) (μ : E) (hn : ∑ i, p i = 1) :
    (∀ u, ∑ i, p i * ⟪y i - μ, u⟫_ℝ = 0) ↔ ∑ i, p i • y i = μ := by
  have expansion (u : E) :
      (∑ i, p i * ⟪y i - μ, u⟫_ℝ) = ⟪(∑ i, p i • y i) - μ, u⟫_ℝ := by
    simp only [inner_sub_left, sum_inner, real_inner_smul_left, mul_sub, Finset.sum_sub_distrib,
      ← Finset.sum_mul, hn, one_mul]
  constructor
  · intro h
    let d := (∑ i, p i • y i) - μ
    have hs : ⟪d, d⟫_ℝ = 0 := (expansion d).symm.trans (h d)
    exact eq_of_sub_eq_zero (inner_self_eq_zero.mp hs)
  · intro h u
    rw [expansion, h, sub_self, inner_zero_left]

omit [Nonempty I] in
private theorem centered_span_separates (k : I → E)
    (span : Submodule.span ℝ (Set.range k) = ⊤) :
    ∀ u : E, u ≠ 0 → ∃ i, ⟪k i, u⟫_ℝ ≠ 0 := by
  intro u nonzero
  by_contra! allZero
  have member : u ∈ Submodule.span ℝ (Set.range k) := by
    rw [span]
    exact Submodule.mem_top
  have h : ⟪u, u⟫_ℝ = 0 := by
    refine Submodule.span_induction (p := fun x _ => ⟪x, u⟫_ℝ = 0) ?_ ?_ ?_ ?_ member
    · rintro _ ⟨i, rfl⟩
      exact allZero i
    · exact inner_zero_left u
    · intro x t _ _ hx ht
      simp [inner_add_left, hx, ht]
    · intro c x _ hx
      simp [real_inner_smul_left, hx]
  exact nonzero (inner_self_eq_zero.mp h)

/-- Universal same-value readout with fixed keys in a finite positive-dimensional cleaned span.
Arbitrary finite offsets are allowed, for example logarithms of positive base weights. -/
theorem exact_dot_softmax_readout [ProperSpace E] [Nontrivial E]
    (p o : I → ℝ) (y : I → E) (hp : ∀ i, 0 < p i) (hn : ∑ i, p i = 1)
    (span : Submodule.span ℝ (Set.range fun i => y i - ∑ j, p j • y j) = ⊤) :
    ∃! θ : E, (∑ i, weights o y θ i • y i) = ∑ i, p i • y i := by
  let μ := ∑ i, p i • y i
  let k (i : I) := y i - μ
  have hpcenter : ∀ u, ∑ i, p i * ⟪k i, u⟫_ℝ = 0 :=
    (normalized_centered_moment_iff p y μ hn).2 rfl
  have separation := centered_span_separates k span
  have chars (θ : E) : (∀ u, ∑ i, weights o k θ i * ⟪k i, u⟫_ℝ = 0) ↔
      (∑ i, weights o y θ i • y i) = μ := by
    have hw (i : I) : weights o k θ i = weights o y θ i := weights_translate_keys o y μ θ i
    simp only [hw]
    exact normalized_centered_moment_iff _ y μ (weights_normalized o y θ)
  obtain ⟨θ, hθ, hu⟩ := exact_centered_match p o k hp hpcenter separation
  exact ⟨θ, (chars θ).mp hθ, fun t h => hu t ((chars t).mpr h)⟩

omit [Nonempty I] in
/-- Zero-dimensional cleaned value space is a genuine singleton case. -/
theorem trivial_value_space_readout [Subsingleton E] (p o : I → ℝ) (y : I → E) :
    ∃! θ : E, (∑ i, weights o y θ i • y i) = ∑ i, p i • y i := by
  exact ⟨0, Subsingleton.elim _ _, fun t _ => Subsingleton.elim t 0⟩

omit [Nonempty I] in
/-- Affine coordinates preserve a matched readout on the original value bank. -/
theorem affine_readout_transfer {F : Type*} [AddCommGroup F] [Module ℝ F]
    (A : E →ₗ[ℝ] F) (origin : F) (y : I → E) (p q : I → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    (matchMoment : ∑ i, p i • y i = ∑ i, q i • y i) :
    (∑ i, p i • (origin + A (y i))) = ∑ i, q i • (origin + A (y i)) := by
  have shift (w : I → ℝ) (hw : ∑ i, w i = 1) :
      (∑ i, w i • (origin + A (y i))) = origin + A (∑ i, w i • y i) := by
    simp only [smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, hw, one_smul,
      map_sum, map_smul]
  rw [shift p hp, shift q hq, matchMoment]


/-- Same one-dimensional readout with a different strict winning key. -/
theorem three_key_changed_winner :
    let y (i : Fin 3) : ℝ := i.val
    let p (i : Fin 3) : ℝ := (3 + 112 * y i - 41 * (y i)^2) / 140
    let q := weights (fun _ => 0) y (Real.log 2)
    0 < p 0 ∧ 0 < p 1 ∧ 0 < p 2 ∧
      ∑ i, p i = 1 ∧ (∑ i, p i * y i) = 10/7 ∧ (∑ i, q i * y i) = 10/7 ∧
      p 0 < p 1 ∧ p 2 < p 1 ∧ q 0 < q 2 ∧ q 1 < q 2 := by
  dsimp only
  let y (i : Fin 3) : ℝ := i.val
  have expTerms (i : Fin 3) :
      Real.exp (logits (fun _ => 0) y (Real.log 2) i) = (2 : ℝ)^i.val := by
    have dot : logits (fun _ => 0) y (Real.log 2) i = (i.val : ℝ) * Real.log 2 := by
      change 0 + Real.log 2 * (i.val : ℝ) = (i.val : ℝ) * Real.log 2
      ring
    rw [dot, Real.exp_nat_mul, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
  have probs (i : Fin 3) : weights (fun _ => 0) y (Real.log 2) i = (2 : ℝ)^i.val / 7 := by
    unfold weights partition
    simp only [expTerms]
    norm_num [Fin.sum_univ_three]
  change _ ∧ _ ∧ _ ∧ _ ∧ _ ∧ ((∑ i, weights (fun _ => 0) y (Real.log 2) i * y i) = _) ∧
    _ ∧ _ ∧ weights (fun _ => 0) y (Real.log 2) 0 < weights (fun _ => 0) y (Real.log 2) 2 ∧
    weights (fun _ => 0) y (Real.log 2) 1 < weights (fun _ => 0) y (Real.log 2) 2
  simp only [probs]
  norm_num [Fin.sum_univ_three, y]

end KAM.ValueSpanMoment
