import HeldMass
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Module

namespace KAM.RadialSignIdentifiability

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def mix (x y : V) (q : ℝ) : V := q • x + (1-q) • y

theorem held_mix_difference (x y : V) (p q : ℝ) :
    mix x y p - mix x y q = (p-q) • (x-y) := by
  unfold mix
  module

theorem held_mix_distance (x y : V) (p q : ℝ) :
    ‖mix x y p - mix x y q‖ = |p-q| * ‖x-y‖ := by
  rw [held_mix_difference,norm_smul,Real.norm_eq_abs]

theorem held_mix_identifiability (x y : V) (p q : ℝ) :
    mix x y p = mix x y q ↔ p = q ∨ x = y := by
  rw [← sub_eq_zero, ← norm_eq_zero, held_mix_distance, mul_eq_zero, abs_eq_zero,
    norm_eq_zero, sub_eq_zero, sub_eq_zero]

theorem exact_mix_image (x y : V) (ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) (l u : Option ℝ) :
    (fun α => mix x y (heldMass ZX ZY α)) '' openVersion l u =
      mix x y '' Set.Ioo (lowerMass ZX ZY l) (upperMass ZX ZY u) := by
  rw [← exact_held_mass_image ZX ZY hX hY l u,Set.image_image]

private theorem oriented_scalar_mix (x y q : ℝ) : mix x y q = y+(x-y)*q := by
  unfold mix
  simp only [smul_eq_mul]
  ring

theorem exact_scalar_read_interval (x y a b : ℝ) (hne : x ≠ y) (hab : a < b) :
    mix x y '' Set.Ioo a b =
      Set.Ioo (min (mix x y a) (mix x y b)) (max (mix x y a) (mix x y b)) := by
  have hpos : x-y > 0 ∨ x-y < 0 := by
    rcases lt_or_gt_of_ne hne with h | h
    · exact Or.inr (sub_neg.mpr h)
    · exact Or.inl (sub_pos.mpr h)
  rcases hpos with h | h
  · have horder : mix x y a < mix x y b := by
      simp only [oriented_scalar_mix, add_lt_add_iff_left]
      exact mul_lt_mul_of_pos_left hab h
    rw [min_eq_left horder.le,max_eq_right horder.le]
    ext r
    constructor
    · rintro ⟨q,hq,rfl⟩
      constructor
      · simp only [oriented_scalar_mix,add_lt_add_iff_left]
        exact mul_lt_mul_of_pos_left hq.1 h
      · simp only [oriented_scalar_mix,add_lt_add_iff_left]
        exact mul_lt_mul_of_pos_left hq.2 h
    · intro hr
      let q := (r-y)/(x-y)
      refine ⟨q,⟨?_,?_⟩,?_⟩
      · apply (lt_div_iff₀ h).2
        have lo := hr.1
        rw [oriented_scalar_mix] at lo
        linarith only [lo, mul_comm a (x-y)]
      · apply (div_lt_iff₀ h).2
        have hi := hr.2
        rw [oriented_scalar_mix] at hi
        linarith only [hi, mul_comm b (x-y)]
      · rw [oriented_scalar_mix]
        dsimp only [q]
        field_simp [sub_ne_zero.mpr hne]
        ring
  · have horder : mix x y b < mix x y a := by
      simp only [oriented_scalar_mix, add_lt_add_iff_left]
      exact mul_lt_mul_of_neg_left hab h
    rw [min_eq_right horder.le,max_eq_left horder.le]
    ext r
    constructor
    · rintro ⟨q,hq,rfl⟩
      constructor
      · simp only [oriented_scalar_mix,add_lt_add_iff_left]
        exact mul_lt_mul_of_neg_left hq.2 h
      · simp only [oriented_scalar_mix,add_lt_add_iff_left]
        exact mul_lt_mul_of_neg_left hq.1 h
    · intro hr
      let q := (r-y)/(x-y)
      refine ⟨q,⟨?_,?_⟩,?_⟩
      · apply (lt_div_iff_of_neg h).2
        have hi := hr.2
        rw [oriented_scalar_mix] at hi
        linarith only [hi, mul_comm a (x-y)]
      · apply (div_lt_iff_of_neg h).2
        have lo := hr.1
        rw [oriented_scalar_mix] at lo
        linarith only [lo, mul_comm b (x-y)]
      · rw [oriented_scalar_mix]
        dsimp only [q]
        field_simp [sub_ne_zero.mpr hne]
        ring

theorem exact_scalar_held_read_interval (x y ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY)
    (l u : Option ℝ) (hne : x ≠ y) (openFits : lowerMass ZX ZY l < upperMass ZX ZY u) :
    let lower := mix x y (lowerMass ZX ZY l)
    let upper := mix x y (upperMass ZX ZY u)
    (fun α => mix x y (heldMass ZX ZY α)) '' openVersion l u =
      Set.Ioo (min lower upper) (max lower upper) := by
  dsimp only
  rw [exact_mix_image x y ZX ZY hX hY l u,exact_scalar_read_interval x y _ _ hne openFits]

theorem sharp_open_mix_width (x y : V) (a b : ℝ) (hab : a < b) :
    (∀ p ∈ Set.Ioo a b, ∀ q ∈ Set.Ioo a b, ‖mix x y p - mix x y q‖ ≤ (b-a)*‖x-y‖) ∧
    (∀ c < (b-a)*‖x-y‖, ∃ p ∈ Set.Ioo a b, ∃ q ∈ Set.Ioo a b, c < ‖mix x y p - mix x y q‖) := by
  constructor
  · intro p hp q hq
    rw [held_mix_distance]
    have bounds : |p-q| ≤ b-a := abs_le.mpr ⟨by linarith [hp.1,hq.2],by linarith [hp.2,hq.1]⟩
    exact mul_le_mul_of_nonneg_right bounds (norm_nonneg _)
  · intro c hc
    by_cases hnegative : c < 0
    · have center : (a+b)/2 ∈ Set.Ioo a b := ⟨by linarith,by linarith⟩
      exact ⟨(a+b)/2,center,(a+b)/2,center,hnegative.trans_le (norm_nonneg _)⟩
    have hN : 0 < ‖x-y‖ := by
      have nn := norm_nonneg (x-y)
      by_contra! no
      have z : ‖x-y‖ = 0 := le_antisymm no nn
      rw [z,mul_zero] at hc
      exact hnegative hc
    have divided : c/‖x-y‖ < b-a := (div_lt_iff₀ hN).2 hc
    let e := ((b-a)-c/‖x-y‖)/4
    have epos : 0 < e := by dsimp only [e]; linarith
    have enonneg : 0 ≤ c/‖x-y‖ := div_nonneg (le_of_not_gt hnegative) hN.le
    have cap : e ≤ (b-a)/4 := by dsimp only [e]; linarith
    have left : a+e ∈ Set.Ioo a b := ⟨by linarith,by linarith⟩
    have right : b-e ∈ Set.Ioo a b := ⟨by linarith,by linarith⟩
    refine ⟨a+e,left,b-e,right,?_⟩
    rw [held_mix_distance,abs_of_neg (by linarith : a+e-(b-e) < 0)]
    apply (div_lt_iff₀ hN).1
    change c/‖x-y‖ < -(a+e-(b-e))
    dsimp only [e]
    linarith

theorem exact_held_width (x y : V) (ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY)
    (l u : Option ℝ) (openFits : lowerMass ZX ZY l < upperMass ZX ZY u) :
    let W := (upperMass ZX ZY u-lowerMass ZX ZY l)*‖x-y‖
    (∀ a ∈ openVersion l u, ∀ b ∈ openVersion l u,
        ‖mix x y (heldMass ZX ZY a)-mix x y (heldMass ZX ZY b)‖ ≤ W) ∧
    (∀ c < W, ∃ a ∈ openVersion l u, ∃ b ∈ openVersion l u,
        c < ‖mix x y (heldMass ZX ZY a)-mix x y (heldMass ZX ZY b)‖) := by
  dsimp only
  have image := exact_held_mass_image ZX ZY hX hY l u
  have widths := sharp_open_mix_width x y _ _ openFits
  constructor
  · intro a ha b hb
    exact widths.1 _ (by rw [← image]; exact ⟨a,ha,rfl⟩)
                   _ (by rw [← image]; exact ⟨b,hb,rfl⟩)
  · intro c hc
    obtain ⟨p,hp,q,hq,strict⟩ := widths.2 c hc
    rw [← image] at hp hq
    obtain ⟨a,ha,rfl⟩ := hp
    obtain ⟨b,hb,rfl⟩ := hq
    exact ⟨a,ha,b,hb,strict⟩

theorem sharp_held_width_not_attained_by_strict_labels (x y : V) (different : x ≠ y)
    (ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) (l u : Option ℝ)
    (a b : ℝ) (ha : a ∈ openVersion l u) (hb : b ∈ openVersion l u) :
    ‖mix x y (heldMass ZX ZY a) - mix x y (heldMass ZX ZY b)‖ <
      (upperMass ZX ZY u-lowerMass ZX ZY l)*‖x-y‖ := by
  have image := exact_held_mass_image ZX ZY hX hY l u
  have p : heldMass ZX ZY a ∈ Set.Ioo (lowerMass ZX ZY l) (upperMass ZX ZY u) := by
    rw [← image]
    exact ⟨a,ha,rfl⟩
  have q : heldMass ZX ZY b ∈ Set.Ioo (lowerMass ZX ZY l) (upperMass ZX ZY u) := by
    rw [← image]
    exact ⟨b,hb,rfl⟩
  rw [held_mix_distance]
  exact mul_lt_mul_of_pos_right (abs_lt.mpr ⟨by linarith [p.1,q.2],by linarith [p.2,q.1]⟩)
    (norm_pos_iff.mpr (sub_ne_zero.mpr different))

theorem constant_held_write_iff_group_means_equal (x y : V) (ZX ZY : ℝ) (hX : 0 < ZX)
    (hY : 0 < ZY) (l u : Option ℝ) (openFits : lowerMass ZX ZY l < upperMass ZX ZY u) :
    (∀ a ∈ openVersion l u, ∀ b ∈ openVersion l u,
      mix x y (heldMass ZX ZY a) = mix x y (heldMass ZX ZY b)) ↔ x = y := by
  constructor
  · intro constant
    by_contra hxy
    have hpositive : 0 < (upperMass ZX ZY u-lowerMass ZX ZY l)*‖x-y‖ :=
      mul_pos (sub_pos.mpr openFits) (norm_pos_iff.mpr (sub_ne_zero.mpr hxy))
    obtain ⟨a,ha,b,hb,h⟩ := (exact_held_width x y ZX ZY hX hY l u openFits).2 0 hpositive
    rw [constant a ha b hb,sub_self,norm_zero] at h
    exact (lt_irrefl 0) h
  · intro h a _ b _
    exact (held_mix_identifiability _ _ _ _).2 (Or.inr h)

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

noncomputable def partition (base : ι → ℝ) : ℝ := ∑ i, Real.exp (base i)

theorem partition_positive [Nonempty ι] (base : ι → ℝ) : 0 < partition base :=
  Finset.sum_pos (fun i _ => Real.exp_pos (base i)) Finset.univ_nonempty

noncomputable def baseValueMean (base : ι → ℝ) (value : ι → V) : V :=
  (partition base)⁻¹ • ∑ i, Real.exp (base i) • value i

noncomputable def groupedSoftmaxWrite (bx : ι → ℝ) (by' : κ → ℝ) (vx : ι → V) (vy : κ → V)
    (α : ℝ) : V :=
  let Z := Real.exp α * partition bx + partition by'
  (∑ i, (Real.exp (α + bx i) / Z) • vx i) + ∑ i, (Real.exp (by' i) / Z) • vy i

theorem grouped_softmax_x_mass (bx : ι → ℝ) (by' : κ → ℝ) (α : ℝ) :
    (∑ i, Real.exp (α+bx i)/(Real.exp α*partition bx+partition by')) =
      heldMass (partition bx) (partition by') α := by
  simp only [Real.exp_add,div_eq_mul_inv,← Finset.sum_mul,← Finset.mul_sum,heldMass,partition]

theorem grouped_softmax_write_is_mix [Nonempty ι] [Nonempty κ]
    (bx : ι → ℝ) (by' : κ → ℝ) (vx : ι → V) (vy : κ → V) (α : ℝ) :
    groupedSoftmaxWrite bx by' vx vy α =
      mix (baseValueMean bx vx) (baseValueMean by' vy) (heldMass (partition bx) (partition by') α) := by
  let zx := partition bx
  let zy := partition by'
  let Z := Real.exp α * zx + zy
  have hx : 0 < zx := partition_positive bx
  have hy : 0 < zy := partition_positive by'
  have hz : 0 < Z := add_pos (mul_pos (Real.exp_pos α) hx) hy
  have left : (Real.exp α*zx/Z)*zx⁻¹ = Real.exp α/Z := by field_simp
  have right : (1-Real.exp α*zx/Z)*zy⁻¹ = Z⁻¹ := by
    field_simp
    dsimp only [Z]
    ring
  have leftTerms :
      (∑ i, (Real.exp (α+bx i)/Z) • vx i) =
      (Real.exp α/Z) • ∑ i, Real.exp (bx i) • vx i := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [Real.exp_add,smul_smul]
    congr 1
    ring
  have rightTerms :
      (∑ i, (Real.exp (by' i)/Z) • vy i) = Z⁻¹ • ∑ i, Real.exp (by' i) • vy i := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [smul_smul]
    congr 1
    ring
  change (∑ i, (Real.exp (α+bx i)/Z) • vx i) + ∑ i, (Real.exp (by' i)/Z) • vy i =
    (Real.exp α*zx/Z) • (zx⁻¹ • ∑ i, Real.exp (bx i) • vx i) +
    (1-Real.exp α*zx/Z) • (zy⁻¹ • ∑ i, Real.exp (by' i) • vy i)
  rw [smul_smul,smul_smul,left,right,leftTerms,rightTerms]

end KAM.RadialSignIdentifiability
