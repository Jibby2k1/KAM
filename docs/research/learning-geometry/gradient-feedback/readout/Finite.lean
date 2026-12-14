import Mathlib.Data.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace FiniteEdit
noncomputable section
variable {ι : Type} [Fintype ι]

def len (x : ι → ℝ) : ℝ := Real.sqrt (∑ i, x i ^ 2)
def adaptive (a m : ι → ℝ) : ι → ℝ := fun i => -a i * m i
def matchRatio (a m f : ι → ℝ) := len (adaptive a f) / len (adaptive a m)
def first (b m g : ℝ) := b*m + (1-b)*g

theorem carryFive (b m h g : ℝ) :
    first b (m-b^4*h) g = first b m g - b^5*h := by
  unfold first
  ring

theorem weightGap (q w a b m h g : ℝ) :
    (q*w-a*first b (m-b^4*h) g) - (q*w-a*first b m g) = a*b^5*h := by
  rw [carryFive]
  ring

theorem nonneg (u : ι → ℝ) : 0 ≤ len u := Real.sqrt_nonneg _

theorem square (u : ι → ℝ) : len u ^ 2 = ∑ i, u i ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

omit [Fintype ι] in
theorem scale (a m : ι → ℝ) (k : ℝ) :
    adaptive a (fun i => k*m i) = (fun i => k*adaptive a m i) := by
  funext i
  unfold adaptive
  ring

theorem scaleLength (a m : ι → ℝ) (k : ℝ) (hk : 0 ≤ k) :
    len (adaptive a (fun i => k*m i)) = k * len (adaptive a m) := by
  apply (sq_eq_sq₀ (nonneg _) (mul_nonneg hk (nonneg _))).mp
  rw [scale, square, mul_pow, square, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [mul_pow]

theorem ratioPos (a m f : ι → ℝ)
    (hm : 0 < len (adaptive a m)) (hf : 0 < len (adaptive a f)) :
    0 < matchRatio a m f := div_pos hf hm

theorem matched (a m f : ι → ℝ) (hm : 0 < len (adaptive a m)) :
    len (adaptive a (fun i => matchRatio a m f * m i)) = len (adaptive a f) := by
  rw [scaleLength a m (matchRatio a m f) (div_nonneg (nonneg (adaptive a f)) hm.le)]
  exact div_mul_cancel₀ _ (ne_of_gt hm)

theorem unique (a m f : ι → ℝ) (k : ℝ)
    (hm : 0 < len (adaptive a m)) (hk : 0 ≤ k) :
    len (adaptive a (fun i => k*m i)) = len (adaptive a f) ↔ k=matchRatio a m f := by
  rw [scaleLength _ _ _ hk]
  exact (eq_div_iff (ne_of_gt hm)).symm

-- A common shift from weight decay remains in the full step length.
theorem afterDecay (s f l : ι → ℝ) (h : len f = len l) :
    len (s+f)^2 - len (s+l)^2 = 2 * ∑ i, s i * (f i-l i) := by
  have hh : ∑ i, f i ^ 2 = ∑ i, l i ^ 2 := by rw [← square, ← square, h]
  rw [square, square, ← Finset.sum_sub_distrib, Finset.mul_sum]
  have hs : ∑ i, ((s+f) i ^ 2 - (s+l) i ^ 2) =
      (∑ i, 2 * (s i * (f i-l i))) + (∑ i, f i ^ 2) - (∑ i, l i ^ 2) := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    simp only [Pi.add_apply]
    ring
  rw [hs, hh]
  ring

-- Correct token logit z, other logit 0.
def nll (z : ℝ) := Real.log (1 + Real.exp (-z))

theorem better (x y : ℝ) (h : x < y) : nll y < nll x := by
  apply Real.strictMonoOn_log
  · change 0 < 1 + Real.exp (-y)
    linarith [Real.exp_pos (-y)]
  · change 0 < 1 + Real.exp (-x)
    linarith [Real.exp_pos (-x)]
  · linarith [Real.exp_lt_exp.mpr (neg_lt_neg h)]

-- T=(21,0), G=(-16,12), C=T+G, finite=G.
theorem exampleGeometry :
    (21:ℝ)^2 + 0^2 = 21^2 ∧ (-16:ℝ)^2 + 12^2 = 20^2 ∧
    (21*(-16:ℝ)+0*12)/(21*20) = -4/5 ∧
    (21-16:ℝ)^2+12^2 = 13^2 ∧
    ((20:ℝ)/13*5)^2 + (20/13*12)^2 = 20^2 := by norm_num

theorem twoReadouts :
    nll (-16/16) > nll ((20/13*5)/16) ∧
    nll (16/16) < nll (-(20/13*5)/16) := by
  constructor <;> apply better <;> norm_num
end
end FiniteEdit
#print axioms FiniteEdit.carryFive
#print axioms FiniteEdit.weightGap
#print axioms FiniteEdit.nonneg
#print axioms FiniteEdit.square
#print axioms FiniteEdit.scale
#print axioms FiniteEdit.scaleLength
#print axioms FiniteEdit.ratioPos
#print axioms FiniteEdit.matched
#print axioms FiniteEdit.unique
#print axioms FiniteEdit.afterDecay
#print axioms FiniteEdit.better
#print axioms FiniteEdit.exampleGeometry
#print axioms FiniteEdit.twoReadouts
