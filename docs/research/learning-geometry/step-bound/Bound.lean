import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
open Real
namespace Bound
noncomputable def A (z : ℝ) := log (1 + exp z)
noncomputable def p (z : ℝ) := exp z / (1 + exp z)
noncomputable def loss (z y : ℝ) := A z - y*z

theorem first (z : ℝ) : HasDerivAt A (p z) z := by
  have h : 0 < 1 + exp z := by linarith [exp_pos z]
  simpa [A,p] using (((hasDerivAt_id' z).exp.const_add 1).log h.ne')

theorem second (z : ℝ) : HasDerivAt p (p z * (1-p z)) z := by
  have h : 0 < 1 + exp z := by linarith [exp_pos z]
  have d := (hasDerivAt_id' z).exp
  unfold p
  convert d.div (d.const_add 1) h.ne' using 1
  field_simp

theorem variance (z : ℝ) : p z * (1-p z) ≤ 1/4 := by
  nlinarith [sq_nonneg (p z - 1/2)]

theorem majorant (f g k : ℝ → ℝ)
    (hf : ∀ x, HasDerivAt f (g x) x) (hg : ∀ x, HasDerivAt g (k x) x)
    (hk : ∀ x, 0 ≤ k x) (h : g 0 = 0) (t : ℝ) (ht : 0 ≤ t) : f 0 ≤ f t := by
  have mg : Monotone g := monotone_of_deriv_nonneg
    (fun x => (hg x).differentiableAt) (fun x => by rw [(hg x).deriv]; exact hk x)
  have df : Differentiable ℝ f := fun x => (hf x).differentiableAt
  have mf : MonotoneOn f (Set.Ici 0) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ici _) df.continuous.continuousOn df.differentiableOn
    intro x hx
    rw [(hf x).deriv, ← h]
    exact mg (interior_subset hx)
  exact mf (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr ht) ht

theorem saving (z d y t : ℝ) (ht : 0 ≤ t) :
    t*((y-p z)*d) - t^2*d^2/8 ≤ loss z y - loss (z+t*d) y := by
  let f := fun x : ℝ => A z + x*(p z*d) + x^2*(d^2/8) - A (z+x*d)
  let g := fun x : ℝ => p z*d + x*(d^2/4) - p (z+x*d)*d
  let k := fun x : ℝ => d^2*(1/4 - p (z+x*d)*(1-p (z+x*d)))
  have line (x : ℝ) : HasDerivAt (fun b => z+b*d) d x := by
    simpa using (((hasDerivAt_id' x).mul_const d).const_add z)
  have hf (x : ℝ) : HasDerivAt f (g x) x := by
    have h := hasDerivAt_id' x
    unfold f g
    convert (((h.mul_const (p z*d)).const_add (A z)).add
      ((h.pow 2).mul_const (d^2/8))).sub ((first (z+x*d)).comp x (line x)) using 1
    simp
    ring
  have hg (x : ℝ) : HasDerivAt g (k x) x := by
    unfold g k
    convert (((hasDerivAt_id' x).mul_const (d^2/4)).const_add (p z*d)).sub
      (((second (z+x*d)).comp x (line x)).mul_const d) using 1
    simp
    ring
  have hk (x : ℝ) : 0 ≤ k x :=
    mul_nonneg (sq_nonneg d) (sub_nonneg.mpr (variance _))
  have H := majorant f g k hf hg hk (by simp [g]) t ht
  unfold f at H
  simp only [zero_mul, add_zero, zero_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true] at H
  unfold loss
  linarith
#print axioms first
#print axioms second
#print axioms variance
#print axioms majorant
#print axioms saving
end Bound

namespace Bound
theorem finite {ι : Type} (s : Finset ι) (z y d : ι → ℝ) (t : ℝ) (ht : 0 ≤ t) :
    t * (∑ i ∈ s, (y i - p (z i)) * d i) - t^2 / 8 * (∑ i ∈ s, d i ^ 2) ≤
    ∑ i ∈ s, (loss (z i) (y i) - loss (z i + t*d i) (y i)) := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro i _
  linarith [saving (z i) (d i) (y i) t ht]

theorem clipped (G V : ℝ) (hg : 0 ≤ G) (hv : 0 < V) :
    let t := min 1 (4*G/V)
    0 ≤ t ∧ t ≤ 1 ∧ t*G/2 ≤ t*G - t^2/8*V := by
  let t := min 1 (4*G/V)
  have a : 0 ≤ t := le_min zero_le_one (div_nonneg (by linarith) hv.le)
  have b : t * V ≤ 4*G := (le_div_iff₀ hv).mp (min_le_right _ _)
  exact ⟨a,min_le_left _ _,by change t*G/2 ≤ t*G - t^2/8*V; linarith [mul_le_mul_of_nonneg_left b a]⟩

#print axioms finite
#print axioms clipped
end Bound
