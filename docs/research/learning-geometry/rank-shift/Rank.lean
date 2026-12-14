import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace RankEdit
noncomputable section
open Real

variable {I R : Type} [Fintype I] [Fintype R]
variable (p d : I → ℝ) (y : I) (π : Equiv.Perm I)

def entropy (w : I → ℝ) := - ∑ i, w i * log (w i)
def slope (w edit : I → ℝ) (target : I) := edit target - ∑ i, w i * edit i

theorem permSum : ∑ i, (p ∘ π) i = ∑ i, p i := Equiv.sum_comp π p

omit [Fintype I] in
theorem permPositive (h : ∀ i, 0 < p i) : ∀ i, 0 < (p ∘ π) i :=
  fun i => h (π i)

theorem permEntropy : entropy (p ∘ π) = entropy p :=
  congrArg Neg.neg (Equiv.sum_comp π (fun i => p i * log (p i)))

theorem slopeDiff (q : I → ℝ) :
    slope q d y - slope p d y = ∑ i, (p i - q i) * d i := by
  simp only [slope, sub_mul, Finset.sum_sub_distrib]
  ring

theorem permSlope :
    slope (p ∘ π) d y - slope p d y = ∑ i, p i * (d i - d (π.symm i)) := by
  have h : (∑ i, p (π i) * d i) = ∑ i, p i * d (π.symm i) := by
    simpa only [Equiv.symm_apply_apply] using Equiv.sum_comp π (fun i => p i * d (π.symm i))
  simp only [slope, Function.comp_apply, h, mul_sub, Finset.sum_sub_distrib]
  ring

variable (w : R → ℝ) (a b : R ≃ I)

-- The slot r carries weight w r. The assignment a sends that slot to token a r.
def assign (v : R → ℝ) (e : R ≃ I) : I → ℝ := v ∘ e.symm

omit [Fintype I] [Fintype R] in
theorem assignAt (r : R) : assign w a (a r) = w r := by
  simp [assign]

theorem assignProb (h : ∑ r, w r = 1) : ∑ i, assign w a i = 1 :=
  (a.symm.sum_comp w).trans h

theorem assignEntropy : entropy (assign w a) = entropy w :=
  congrArg Neg.neg (a.symm.sum_comp (fun r => w r * log (w r)))

theorem sameEntropy : entropy (assign w a) = entropy (assign w b) :=
  (assignEntropy w a).trans (assignEntropy w b).symm

theorem assignMean : ∑ i, assign w a i * d i = ∑ r, w r * d (a r) := by
  symm
  exact Fintype.sum_equiv a _ _ (fun r => by rw [assignAt])

theorem rankEffect :
    slope (assign w b) d y - slope (assign w a) d y =
      ∑ r, w r * (d (a r) - d (b r)) := by
  simp only [slope, assignMean, mul_sub, Finset.sum_sub_distrib]
  ring

theorem twoStage (v : R → ℝ) :
    slope (assign w b) d y - slope (assign v a) d y =
      (∑ r, (v r - w r) * d (a r)) + ∑ r, w r * (d (a r) - d (b r)) := by
  simp only [slope, assignMean, sub_mul, mul_sub, Finset.sum_sub_distrib]
  ring

variable [DecidableEq I] (i j : I)

theorem swapEffect :
    slope (p ∘ Equiv.swap i j) d y - slope p d y =
      (p i - p j) * (d i - d j) := by
  rw [slopeDiff]
  have h : ∀ k, (p k - (p ∘ Equiv.swap i j) k) * d k =
      (if k = i then (p i - p j) * d i else 0) +
      (if k = j then (p j - p i) * d j else 0) := by
    intro k
    by_cases hi : k = i
    · subst k
      by_cases hij : i = j
      · subst i
        simp
      · simp [hij]
    · by_cases hj : k = j
      · subst k
        simp [hi]
      · simp [Equiv.swap_apply_of_ne_of_ne hi hj, hi, hj]
  simp only [h, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  ring

theorem swapImproves (hp : p j < p i) (hd : d j < d i) :
    slope p d y < slope (p ∘ Equiv.swap i j) d y := by
  apply sub_pos.mp
  rw [swapEffect]
  exact mul_pos (sub_pos.mpr hp) (sub_pos.mpr hd)

theorem swapHurts (hp : p j < p i) (hd : d i < d j) :
    slope (p ∘ Equiv.swap i j) d y < slope p d y := by
  apply sub_neg.mp
  rw [swapEffect]
  exact mul_neg_of_pos_of_neg (sub_pos.mpr hp) (sub_neg.mpr hd)

end
end RankEdit
#print axioms RankEdit.permSum
#print axioms RankEdit.permPositive
#print axioms RankEdit.permEntropy
#print axioms RankEdit.slopeDiff
#print axioms RankEdit.permSlope
#print axioms RankEdit.assignAt
#print axioms RankEdit.assignProb
#print axioms RankEdit.assignEntropy
#print axioms RankEdit.sameEntropy
#print axioms RankEdit.assignMean
#print axioms RankEdit.rankEffect
#print axioms RankEdit.twoStage
#print axioms RankEdit.swapEffect
#print axioms RankEdit.swapImproves
#print axioms RankEdit.swapHurts
