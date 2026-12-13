import KeyCost

noncomputable section
namespace PairMargin
open KeyCost

variable {D : Type*} [Fintype D]
def edited (q b k : Vec D) (a : ℝ) := dot q k - affine a b k

theorem add_residual (q b k : Vec D) (a : ℝ) :
    edited q b k a = radial q k + residual a b k := by
  unfold edited radial residual
  ring

theorem margin_shift (q b k l : Vec D) (a : ℝ) :
    edited q b k a - edited q b l a =
    radial q k - radial q l + (cost (k - b) - cost (l - b)) := by
  rw [add_residual, add_residual, centered_cost, centered_cost]
  ring

/-- Exact threshold for the original winner k to lose or tie against l. -/
theorem loss_iff (q b k l : Vec D) (a : ℝ) :
    edited q b k a ≤ edited q b l a ↔
    radial q k - radial q l ≤ cost (l - b) - cost (k - b) := by
  constructor <;> intro h <;> linarith [margin_shift q b k l a]

variable {I : Type*}
theorem preserve_top (q b : Vec D) (K : I → Vec D) (a u : ℝ) (i : I)
    (upper : ∀ j, cost (K j - b) ≤ u)
    (gap : ∀ j, j ≠ i → u - cost (K i - b) < radial q (K i) - radial q (K j)) :
    ∀ j, j ≠ i → edited q b (K j) a < edited q b (K i) a := by
  intro j h
  apply lt_of_not_ge
  intro lost
  linarith [(loss_iff q b (K i) (K j) a).mp lost, upper j, gap j h]

/-- The constant 2 in this pair bound follows from the parallelogram identity. -/
theorem loss_energy (q b k l : Vec D) (a : ℝ)
    (wins : radial q l ≤ radial q k) (lost : edited q b k a ≤ edited q b l a) :
    (radial q k - radial q l)^2 ≤ 2 * ((residual a b k)^2 + (residual a b l)^2) := by
  rw [add_residual, add_residual] at lost
  have h : radial q k - radial q l ≤ residual a b l - residual a b k := by linarith
  have g := pow_le_pow_left₀ (sub_nonneg.mpr wins) h 2
  linarith [sq_nonneg (residual a b l + residual a b k)]

/-- A disagreement in either direction costs squared margin. -/
theorem disputed (x y r s : ℝ) (h : (x-y)*(x+r-(y+s)) ≤ 0) :
    (x-y)^2 ≤ (r-s)^2 := by
  linarith [sq_nonneg (x-y+(r-s))]

variable [Fintype I]
def flip (x y r s m : ℝ) : ℝ :=
  if (x-y)*(x+r-(y+s)) ≤ 0 ∧ m ≤ |x-y| then 1 else 0

theorem one_pair (x y r s m : ℝ) (hm : 0 ≤ m) :
    m^2 * flip x y r s m ≤ (r-s)^2 := by
  unfold flip
  split
  · next h =>
    rw [mul_one]
    have g := pow_le_pow_left₀ hm h.2 2
    rw [sq_abs] at g
    exact g.trans (disputed x y r s h.1)
  · rw [mul_zero]
    exact sq_nonneg _

theorem dispersion (r : I → ℝ) :
    ∑ i, ∑ j, (r i - r j)^2 =
    2 * (Fintype.card I : ℝ) * (∑ i, (r i)^2) - 2 * (∑ i, r i)^2 := by
  have h (i j : I) : (r i - r j)^2 = (r i)^2 + (r j)^2 - 2*r i*r j := by ring
  simp only [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul]
  ring

theorem flip_bound (x r : I → ℝ) (m : ℝ) (hm : 0 ≤ m) :
    m^2 * (∑ i, ∑ j, flip (x i) (x j) (r i) (r j) m) ≤
    2 * (Fintype.card I : ℝ) * (∑ i, (r i)^2) - 2 * (∑ i, r i)^2 := by
  rw [← dispersion]
  simp only [Finset.mul_sum]
  exact Finset.sum_le_sum fun _ _ => Finset.sum_le_sum fun _ _ => one_pair _ _ _ _ m hm

/-- Direct instance of the count bound for a frozen radial row with an affine replacement. -/
theorem radial_count (q b : Vec D) (K : I → Vec D) (a m : ℝ) (hm : 0 ≤ m) :
    m^2 * (∑ i, ∑ j,
        if (radial q (K i) - radial q (K j)) *
            (edited q b (K i) a - edited q b (K j) a) ≤ 0 ∧
            m ≤ |radial q (K i) - radial q (K j)| then (1 : ℝ) else 0) ≤
    2 * (Fintype.card I : ℝ) * sse K a b - 2 * (∑ i, residual a b (K i))^2 := by
  simp only [add_residual]
  exact flip_bound (fun i => radial q (K i)) (fun i => residual a b (K i)) m hm

/-- For two equal and opposite residuals which erase the margin, the scalar bound is tight. -/
theorem sharp_pair (m : ℝ) (hm : 0 < m) :
    m^2 * flip m 0 (-m/2) (m/2) m = 2 * ((-m/2)^2 + (m/2)^2) := by
  have h : m + -m/2 - (0 + m/2) = 0 := by ring
  simp only [flip, h, mul_zero, le_refl, sub_zero, abs_of_pos hm, and_self, if_true]
  ring

end PairMargin
#print axioms PairMargin.add_residual
#print axioms PairMargin.margin_shift
#print axioms PairMargin.loss_iff
#print axioms PairMargin.preserve_top
#print axioms PairMargin.loss_energy
#print axioms PairMargin.disputed
#print axioms PairMargin.one_pair
#print axioms PairMargin.dispersion
#print axioms PairMargin.flip_bound
#print axioms PairMargin.radial_count
#print axioms PairMargin.sharp_pair
