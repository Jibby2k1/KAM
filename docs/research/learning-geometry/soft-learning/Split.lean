import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SplitScore
open Real Finset
noncomputable section
variable {ι : Type*}

def mass (s : Finset ι) (p : ι → ℝ) := ∑ i ∈ s, p i
def cond (s : Finset ι) (p : ι → ℝ) (i : ι) := p i / mass s p
def avg (s : Finset ι) (w f : ι → ℝ) := ∑ i ∈ s, w i * f i
def center (s : Finset ι) (w p : ι → ℝ) (i : ι) :=
  log (p i) - avg s w (fun j => log (p j))

variable {s : Finset ι} {i : ι} {p q w : ι → ℝ}

theorem massPos (hp : ∀ j, 0 < p j) (hi : i ∈ s) : 0 < mass s p :=
  sum_pos (fun j _ => hp j) ⟨i,hi⟩

theorem normalize (hp : ∀ j, 0 < p j) (hi : i ∈ s) :
    ∑ j ∈ s, cond s p j = 1 := by
  simp_rw [cond, div_eq_mul_inv]
  rw [← sum_mul]
  exact mul_inv_cancel₀ (massPos hp hi).ne'

theorem split (hp : ∀ j, 0 < p j) (hi : i ∈ s) :
    log (p i) = log (mass s p) + log (cond s p i) := by
  rw [cond, log_div (hp i).ne' (massPos hp hi).ne']
  ring

theorem change (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j) (hi : i ∈ s) :
    log (q i) - log (p i) =
      (log (mass s q) - log (mass s p)) + (log (cond s q i) - log (cond s p i)) := by
  rw [split hp hi, split hq hi]
  ring

theorem complement [Fintype ι] [DecidableEq ι] (h : ∑ j, p j = 1) (s : Finset ι) :
    mass sᶜ p = 1 - mass s p := by
  have eq := sum_add_sum_compl s p
  unfold mass
  rw [h] at eq
  linarith

theorem familiar [Fintype ι] [DecidableEq ι] (hp : ∀ j, 0 < p j)
    (h : ∑ j, p j = 1) (hi : i ∉ s) :
    log (p i) = log (1 - mass s p) + log (cond sᶜ p i) := by
  rw [← complement h s]
  exact split hp (mem_compl.mpr hi)

theorem soft (hp : ∀ j, 0 < p j) (hw : ∑ j ∈ s, w j = 1) :
    avg s w (fun i => log (p i)) =
      log (mass s p) + avg s w (fun i => log (cond s p i)) := by
  unfold avg
  calc
    _ = ∑ i ∈ s, (w i * log (mass s p) + w i * log (cond s p i)) := by
      apply sum_congr rfl
      intro j hj
      dsimp only
      rw [split hp hj, mul_add]
    _ = _ := by rw [sum_add_distrib, ← sum_mul, hw, one_mul]

theorem eighth (hp : ∀ j, 0 < p j) (hw : ∑ j ∈ s, w j = 1) (hi : i ∈ s) :
    (7/8)*log (p i) + (1/8)*avg s w (fun j => log (p j)) =
    log (mass s p) + ((7/8)*log (cond s p i) +
      (1/8)*avg s w (fun j => log (cond s p j))) := by
  rw [soft hp hw, split hp hi]
  ring

theorem centerScale (hp : ∀ j, 0 < p j) (hw : ∑ j ∈ s, w j = 1) (hi : i ∈ s)
    {k : ℝ} (hk : 0 < k) (he : ∀ j ∈ s, q j = k * p j) :
    center s w q i = center s w p i := by
  have eq : avg s w (fun j => log (q j)) =
      log k + avg s w (fun j => log (p j)) := by
    unfold avg
    calc
      _ = ∑ j ∈ s, (w j * log k + w j * log (p j)) := by
        apply sum_congr rfl
        intro j hj
        dsimp only
        rw [he j hj, log_mul hk.ne' (hp j).ne', mul_add]
      _ = _ := by rw [sum_add_distrib, ← sum_mul, hw, one_mul]
  unfold center
  rw [eq, he i hi, log_mul hk.ne' (hp i).ne']
  ring

theorem conditionalCenter (hp : ∀ j, 0 < p j) (hw : ∑ j ∈ s, w j = 1) (hi : i ∈ s) :
    center s w (cond s p) i = center s w p i := by
  apply centerScale hp hw hi (inv_pos.mpr (massPos hp hi))
  intro j _
  rw [cond, div_eq_mul_inv, mul_comm]

theorem centerConverse (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j)
    (he : ∀ j ∈ s, center s w q j = center s w p j) :
    ∃ k : ℝ, 0 < k ∧ ∀ j ∈ s, q j = k * p j := by
  let a := avg s w (fun j => log (q j)) - avg s w (fun j => log (p j))
  refine ⟨exp a, exp_pos _, ?_⟩
  intro j hj
  have h := he j hj
  unfold center at h
  have e : log (q j) = a + log (p j) := by unfold a; linarith
  calc
    q j = exp (log (q j)) := (exp_log (hq j)).symm
    _ = _ := by rw [e, exp_add, exp_log (hp j)]

end
end SplitScore
#print axioms SplitScore.massPos
#print axioms SplitScore.normalize
#print axioms SplitScore.split
#print axioms SplitScore.change
#print axioms SplitScore.complement
#print axioms SplitScore.familiar
#print axioms SplitScore.soft
#print axioms SplitScore.eighth
#print axioms SplitScore.centerScale
#print axioms SplitScore.conditionalCenter
#print axioms SplitScore.centerConverse
