import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Fintype.BigOperators

noncomputable section
namespace Singleton

variable {K H C X : Type} [Fintype K]

/-- K indexes the visible keys of one query. -/
def prob (s : K → ℝ) (k : K) := Real.exp (s k) / ∑ i, Real.exp (s i)

def attend (s : K → ℝ) (v : K → C → ℝ) : C → ℝ :=
  fun c => ∑ k, prob s k * v k c

theorem unit_weight [Unique K] (s : K → ℝ) (k : K) : prob s k = 1 := by
  rw [prob, Fintype.sum_unique, Subsingleton.elim k default]
  exact div_self (Real.exp_pos _).ne'

theorem only_value [Unique K] (s : K → ℝ) (v : K → C → ℝ) :
    attend s v = v default := by
  funext c
  simp only [attend, Fintype.sum_unique, unit_weight, one_mul]

/-- The state can include a residual stream, positions and model parameters.
    The map after attention receives values but no separate score input. -/
def block (s : X → H → K → ℝ) (v : X → H → K → C → ℝ)
    (after : X → (H → C → ℝ) → X) (x : X) :=
  after x (fun h => attend (s x h) (v x h))

theorem single_step [Unique K] (s : X → H → K → ℝ) (v : X → H → K → C → ℝ)
    (after : X → (H → C → ℝ) → X) (x : X) :
    block s v after x = after x (fun h => v x h default) := by
  simp only [block, only_value]

def stack (s : ℕ → X → H → K → ℝ) (v : ℕ → X → H → K → C → ℝ)
    (after : ℕ → X → (H → C → ℝ) → X) (x : X) : ℕ → X
  | 0 => x
  | n + 1 => block (s n) (v n) (after n) (stack s v after x n)

theorem scores_irrelevant [Unique K] (s t : ℕ → X → H → K → ℝ)
    (v : ℕ → X → H → K → C → ℝ) (after : ℕ → X → (H → C → ℝ) → X)
    (x : X) (n : ℕ) :
    stack s v after x n = stack t v after x n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [stack, stack, ih, single_step, single_step]

/-- u gives incoming preactivations and w the outgoing weights.
    Each readout coordinate has an unchanged bias. -/
def project [Fintype C] (act : ℝ → ℝ) (u : C → ℝ) (w : H → C → ℝ)
    (bias : H → ℝ) : H → ℝ := fun h => bias h + ∑ j, w h j * act (u j)

theorem relabel [Fintype C] (p : Equiv.Perm C) (act : ℝ → ℝ) (u : C → ℝ)
    (w : H → C → ℝ) (bias : H → ℝ) :
    project act (fun j => u (p j)) (fun h j => w h (p j)) bias =
    project act u w bias := by
  funext h
  unfold project
  exact congrArg (bias h + ·) (Equiv.sum_comp p fun j => w h j * act (u j))

/-- Without compensation each moved feature contributes its change times the old weight. -/
theorem unpaired_change [Fintype C] (p : Equiv.Perm C) (act : ℝ → ℝ) (u : C → ℝ)
    (w : H → C → ℝ) (bias : H → ℝ) (h : H) :
    project act (fun j => u (p j)) w bias h - project act u w bias h =
    ∑ j, w h j * (act (u (p j)) - act (u j)) := by
  simp only [project, add_sub_add_left_eq_sub, mul_sub, Finset.sum_sub_distrib]

end Singleton
#print axioms Singleton.unit_weight
#print axioms Singleton.only_value
#print axioms Singleton.single_step
#print axioms Singleton.scores_irrelevant
#print axioms Singleton.relabel
#print axioms Singleton.unpaired_change
