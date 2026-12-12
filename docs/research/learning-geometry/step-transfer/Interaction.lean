import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
namespace Interaction
noncomputable def gain (x z : ℝ) := x - Real.log z
theorem cancel (p r a b c : ℝ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    gain (p+r) c - gain p a - gain r b = Real.log (a*b/c) := by
  rw [Real.log_div (mul_pos ha hb).ne' hc.ne', Real.log_mul ha.ne' hb.ne']
  unfold gain
  ring
theorem sign (p r a b c : ℝ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    0 < gain (p+r) c - gain p a - gain r b ↔ c - a*b < 0 := by
  rw [cancel p r a b c ha hb hc, Real.log_pos_iff (div_pos (mul_pos ha hb) hc).le,
    one_lt_div hc, sub_neg]
theorem shift (p r a b c : ℝ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (s t : ℝ) :
    gain (p+r) c - gain p a - gain r b =
    gain (s+t) c - gain s a - gain t b := by
  rw [cancel p r a b c ha hb hc, cancel s t a b c ha hb hc]
end Interaction
#print axioms Interaction.cancel
#print axioms Interaction.sign
#print axioms Interaction.shift

namespace Interaction
open Finset
variable {ι : Type} [Fintype ι] [Nonempty ι]
noncomputable def norm (f : ι → ℝ) := ∑ i, Real.exp (f i)
theorem positive (f : ι → ℝ) : 0 < norm f :=
  sum_pos (fun i _ => Real.exp_pos (f i)) univ_nonempty
omit [Nonempty ι] in
theorem moment (f x : ι → ℝ) :
    (∑ i, Real.exp (f i) / norm f * Real.exp (x i)) = norm (f+x) / norm f := by
  unfold norm
  simp only [div_eq_mul_inv, Finset.sum_mul]
  apply sum_congr rfl
  intro i _
  rw [Pi.add_apply, Real.exp_add]
  ring
noncomputable def ll (f : ι → ℝ) (i : ι) := f i - Real.log (norm f)
theorem improvement (f x : ι → ℝ) (i : ι) :
    ll (f+x) i - ll f i = gain (x i) (norm (f+x) / norm f) := by
  unfold ll gain
  rw [Pi.add_apply, Real.log_div (positive _).ne' (positive _).ne']
  ring
theorem exactInteraction (f p r : ι → ℝ) (i : ι) :
    (ll (f+(p+r)) i - ll f i) - (ll (f+p) i - ll f i) - (ll (f+r) i - ll f i) =
    Real.log (((∑ j, Real.exp (f j) / norm f * Real.exp (p j)) *
      (∑ j, Real.exp (f j) / norm f * Real.exp (r j))) /
      (∑ j, Real.exp (f j) / norm f * Real.exp ((p+r) j))) := by
  rw [improvement, improvement, improvement, moment, moment, moment, Pi.add_apply]
  exact cancel _ _ _ _ _ (div_pos (positive _) (positive _))
    (div_pos (positive _) (positive _)) (div_pos (positive _) (positive _))
end Interaction
#print axioms Interaction.positive
#print axioms Interaction.moment
#print axioms Interaction.improvement
#print axioms Interaction.exactInteraction

namespace Interaction
open Finset
variable {ι : Type} [Fintype ι] [Nonempty ι]
noncomputable def prob (f : ι → ℝ) (i : ι) := Real.exp (f i) / norm f
theorem total (f : ι → ℝ) : ∑ i, prob f i = 1 := by
  simp only [prob, div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (positive f).ne'
noncomputable def kl (f x : ι → ℝ) :=
  ∑ i, prob f i * (ll f i - ll (f+x) i)
theorem targetCost (f x : ι → ℝ) (y : ι) :
    ll (f+x) y - ll f y = (x y - ∑ i, prob f i * x i) - kl f x := by
  have h : kl f x = Real.log (norm (f+x) / norm f) - ∑ i, prob f i * x i := by
    unfold kl
    calc
      _ = ∑ i, (prob f i * Real.log (norm (f+x) / norm f) - prob f i * x i) := by
        apply sum_congr rfl
        intro i _
        rw [← neg_sub, improvement]
        unfold gain
        ring
      _ = _ := by rw [sum_sub_distrib, ← sum_mul, total, one_mul]
  rw [improvement, h]
  unfold gain
  ring
theorem geometryCost (f p r : ι → ℝ) (i : ι) :
    (ll (f+(p+r)) i - ll f i) - (ll (f+p) i - ll f i) - (ll (f+r) i - ll f i) =
    kl f p + kl f r - kl f (p+r) := by
  rw [targetCost, targetCost, targetCost]
  simp only [Pi.add_apply, mul_add, sum_add_distrib]
  ring
end Interaction
#print axioms Interaction.total
#print axioms Interaction.targetCost
#print axioms Interaction.geometryCost
