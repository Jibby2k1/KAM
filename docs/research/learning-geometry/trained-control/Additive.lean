import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Four history pairs, one real score, and a common bank of paired reference histories. -/

noncomputable section
namespace AdditiveGeometry

/-- Entries in row-major order (00, 01, 10, 11). -/
structure Grid where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ

def mixed (z : Grid) : ℝ := z.a - z.b - z.c + z.d
def total (w : Grid) : ℝ := w.a + w.b + w.c + w.d
def flat (s : ℝ) : Grid := ⟨s,s,s,s⟩
def shift (z : Grid) (s : ℝ) : Grid := ⟨z.a+s,z.b+s,z.c+s,z.d+s⟩
def rowsCols (i j k l : ℝ) : Grid := ⟨i+k,i+l,j+k,j+l⟩

theorem additive_iff (z : Grid) :
    mixed z = 0 ↔ ∃ i j k l, z = rowsCols i j k l := by
  constructor
  · intro h
    refine ⟨z.a, z.c, 0, z.b - z.a, ?_⟩
    cases z
    simp [rowsCols]
    unfold mixed at h
    linarith
  · rintro ⟨i,j,k,l,rfl⟩
    simp only [mixed, rowsCols]
    ring

/-- Weighted average of z(row, refCol) + z(refRow, col) − z(refRow, refCol).
    The four summands in each coordinate follow the same anchor order. -/
def bank (z w : Grid) : Grid :=
  ⟨w.a*z.a + w.b*z.a + w.c*z.a + w.d*(z.b+z.c-z.d),
   w.a*z.b + w.b*z.b + w.c*(z.a+z.d-z.c) + w.d*z.b,
   w.a*z.c + w.b*(z.d+z.a-z.b) + w.c*z.c + w.d*z.c,
   w.a*(z.c+z.b-z.a) + w.b*z.d + w.c*z.d + w.d*z.d⟩

def repair (z t : Grid) : Grid := ⟨z.a-t.a,z.b+t.b,z.c+t.c,z.d-t.d⟩

theorem bank_residual (z w : Grid) (h : total w = 1) :
    bank z w = repair z ⟨w.d*mixed z,w.c*mixed z,w.b*mixed z,w.a*mixed z⟩ := by
  have ha : w.a = 1 - w.b - w.c - w.d := by unfold total at h; linarith
  simp only [bank, repair, mixed, ha, Grid.mk.injEq]
  refine ⟨?_,?_,?_,?_⟩ <;> ring

theorem bank_additive (z w : Grid) : mixed (bank z w) = 0 := by
  unfold mixed bank
  dsimp
  ring

def loss (v z y : Grid) : ℝ := v.a*(z.a-y.a)^2 + v.b*(z.b-y.b)^2 +
                               v.c*(z.c-y.c)^2 + v.d*(z.d-y.d)^2

def project (z : Grid) : Grid := repair z (flat (mixed z / 4))

theorem uniform_projection (z : Grid) : bank z (flat (1/4)) = project z := by
  rw [bank_residual z (flat (1/4)) (by unfold total flat; norm_num)]
  simp only [project, flat, div_eq_mul_inv, one_mul, mul_comm]

theorem projection_additive (z : Grid) : mixed (project z) = 0 := by
  rw [← uniform_projection]
  exact bank_additive z _

theorem projection_loss (z : Grid) :
    loss (flat 1) z (project z) = mixed z ^ 2 / 4 := by
  simp only [loss, project, repair, flat]
  ring

theorem pythagoras (z y : Grid) (hy : mixed y = 0) :
    loss (flat 1) z y = loss (flat 1) z (project z) + loss (flat 1) (project z) y := by
  have hd : y.d = y.b + y.c - y.a := by unfold mixed at hy; linarith
  simp only [loss, project, repair, flat, mixed, hd]
  ring

theorem minimum (z y : Grid) (hy : mixed y = 0) :
    mixed z ^ 2 / 4 ≤ loss (flat 1) z y := by
  rw [pythagoras z y hy, projection_loss]
  apply le_add_of_nonneg_right
  simp only [loss, flat, one_mul]
  exact add_nonneg (add_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _))
    (sq_nonneg _)) (sq_nonneg _)

theorem unique_best (z y : Grid) (hy : mixed y = 0) :
    loss (flat 1) z y = mixed z ^ 2 / 4 ↔ y = project z := by
  constructor
  · rw [pythagoras z y hy, projection_loss]
    intro h
    have hzero : loss (flat 1) (project z) y = 0 := by linarith
    generalize project z = t at hzero ⊢
    simp only [loss, flat, one_mul] at hzero
    have sq : ∀ a b c d : ℝ, a^2 + b^2 + c^2 + d^2 = 0 →
        a=0 ∧ b=0 ∧ c=0 ∧ d=0 := by
      intro a b c d he
      refine ⟨?_,?_,?_,?_⟩ <;>
        nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg c, sq_nonneg d]
    obtain ⟨ha,hb,hc,hd⟩ := sq _ _ _ _ hzero
    cases t
    cases y
    simp only [Grid.mk.injEq]
    refine ⟨?_,?_,?_,?_⟩ <;> linarith
  · rintro rfl
    exact projection_loss z

theorem bank_cost (z w : Grid) (h : total w = 1) :
    loss (flat 1) z (bank z w) =
      4 * (w.a^2 + w.b^2 + w.c^2 + w.d^2) * loss (flat 1) z (project z) := by
  rw [bank_residual z w h, projection_loss]
  simp only [loss, flat, repair]
  ring

theorem anchor_cost (z : Grid) :
    loss (flat 1) z (bank z ⟨0,0,0,1⟩) = 4 * loss (flat 1) z (project z) := by
  rw [bank_cost z _ (by unfold total; norm_num)]
  norm_num

/-- Balanced row and column marginals can conceal a fixed additive score shift. -/
theorem balanced_shift (z : Grid) (u : ℝ) :
    bank z ⟨u,1/2-u,1/2-u,u⟩ = shift (project z) ((1/4-u)*mixed z) := by
  simp only [bank, shift, project, repair, flat, mixed, Grid.mk.injEq]
  refine ⟨?_,?_,?_,?_⟩ <;> ring

theorem diagonal_cost (z : Grid) :
    loss (flat 1) z (bank z ⟨1/2,0,0,1/2⟩) = 2 * loss (flat 1) z (project z) := by
  rw [bank_cost z _ (by unfold total; norm_num)]
  norm_num

/-- Inverse cell weights determine the optimum under unequal weighting. -/
def inverseMass (v : Grid) : ℝ := 1/v.a + 1/v.b + 1/v.c + 1/v.d

def weighted (z v : Grid) : Grid :=
  let k := mixed z / inverseMass v
  repair z ⟨k/v.a,k/v.b,k/v.c,k/v.d⟩

theorem weighted_additive (z v : Grid) (hv : 0 < inverseMass v) :
    mixed (weighted z v) = 0 := by
  let k := mixed z / inverseMass v
  have h : k * inverseMass v = mixed z := div_mul_cancel₀ _ hv.ne'
  change mixed (repair z ⟨k/v.a,k/v.b,k/v.c,k/v.d⟩) = 0
  calc
    _ = mixed z - k * inverseMass v := by
      simp only [mixed, repair, inverseMass, div_eq_mul_inv]
      ring
    _ = 0 := by rw [h, sub_self]

theorem coordinate (v z y k : ℝ) (hv : v ≠ 0) :
    v*(z-y)^2 = v*(z-k/v-y)^2 + 2*k*(z-y) - k^2/v := by
  have hk : v * (k/v) = k := mul_div_cancel₀ _ hv
  calc
    _ = v*(z-k/v-y)^2 + 2*(v*(k/v))*(z-y) - (v*(k/v))*(k/v) := by ring
    _ = _ := by rw [hk]; ring

theorem weighted_excess (z v y : Grid) (ha : 0 < v.a) (hb : 0 < v.b)
    (hc : 0 < v.c) (hd : 0 < v.d) (hy : mixed y = 0) :
    loss v z y = mixed z ^ 2 / inverseMass v + loss v (weighted z v) y := by
  have hv : 0 < inverseMass v := add_pos (add_pos (add_pos (one_div_pos.mpr ha)
    (one_div_pos.mpr hb)) (one_div_pos.mpr hc)) (one_div_pos.mpr hd)
  let k := mixed z / inverseMass v
  have hk : k * inverseMass v = mixed z := div_mul_cancel₀ _ hv.ne'
  change loss v z y = mixed z ^ 2 / inverseMass v +
    loss v (repair z ⟨k/v.a,k/v.b,k/v.c,k/v.d⟩) y
  calc
    _ = (2*k*(mixed z - mixed y) - k^2 * inverseMass v) +
        loss v (repair z ⟨k/v.a,k/v.b,k/v.c,k/v.d⟩) y := by
      simp only [loss, mixed, repair, inverseMass]
      rw [coordinate _ _ _ k ha.ne', coordinate v.b z.b y.b (-k) hb.ne',
          coordinate v.c z.c y.c (-k) hc.ne', coordinate v.d z.d y.d k hd.ne']
      ring
    _ = _ := by
      rw [hy, sub_zero, sq k, mul_assoc k k, hk]
      dsimp [k]
      ring

end AdditiveGeometry

#print axioms AdditiveGeometry.additive_iff
#print axioms AdditiveGeometry.bank_residual
#print axioms AdditiveGeometry.bank_additive
#print axioms AdditiveGeometry.uniform_projection
#print axioms AdditiveGeometry.projection_additive
#print axioms AdditiveGeometry.projection_loss
#print axioms AdditiveGeometry.pythagoras
#print axioms AdditiveGeometry.minimum
#print axioms AdditiveGeometry.unique_best
#print axioms AdditiveGeometry.bank_cost
#print axioms AdditiveGeometry.anchor_cost
#print axioms AdditiveGeometry.balanced_shift
#print axioms AdditiveGeometry.diagonal_cost
#print axioms AdditiveGeometry.weighted_additive
#print axioms AdditiveGeometry.coordinate
#print axioms AdditiveGeometry.weighted_excess
