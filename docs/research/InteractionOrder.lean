import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
### Interaction order on a full factorial binding fixture

Each cue has two values. A term invariant under flipping one cue omits the
joint interaction of all cues. The alternating contrast extracts this missing
interaction without assumptions on the values of the other terms.
-/

namespace KAM.InteractionOrder

open scoped BigOperators

def Cube : ℕ → Type
  | 0 => Unit
  | n + 1 => Bool × Cube n

def flip : (n : ℕ) → Fin n → Cube n → Cube n
  | 0, i, _ => Fin.elim0 i
  | n + 1, i, x => Fin.cases (!x.1, x.2) (fun j => (x.1, flip n j x.2)) i

def orientation : (n : ℕ) → Cube n → ℝ
  | 0, _ => 1
  | n + 1, x => if x.1 then orientation n x.2 else -orientation n x.2

noncomputable def contrast : (n : ℕ) → (Cube n → ℝ) → ℝ
  | 0, f => f ()
  | n + 1, f => contrast n (fun x => f (true, x)) - contrast n (fun x => f (false, x))

theorem contrast_zero (n : ℕ) : contrast n (fun _ => 0) = 0 := by
  cases n <;> simp [contrast]

theorem contrast_add (n : ℕ) (f g : Cube n → ℝ) :
    contrast n (fun x => f x + g x) = contrast n f + contrast n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [contrast, ih]; ring

theorem contrast_neg (n : ℕ) (f : Cube n → ℝ) :
    contrast n (fun x => -f x) = -contrast n f := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [contrast, ih]; ring

theorem contrast_sum {I : Type*} (n : ℕ) (terms : Finset I) (f : I → Cube n → ℝ) :
    contrast n (fun x => ∑ i ∈ terms, f i x) = ∑ i ∈ terms, contrast n (f i) := by
  classical
  induction terms using Finset.induction_on with
  | empty => simp [contrast_zero]
  | @insert i remaining h ih => simp only [Finset.sum_insert h, contrast_add, ih]

/-- Ignoring any one cue makes the full alternating contrast zero. -/
theorem missing_cue_zero_contrast (n : ℕ) (i : Fin n) (f : Cube n → ℝ)
    (independent : ∀ x, f (flip n i x) = f x) : contrast n f = 0 := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    refine Fin.cases ?_ (fun j => ?_) i independent
    · intro fixed
      have same : (fun x : Cube n => f (true, x)) = fun x => f (false, x) := by
        funext x
        simpa [flip] using fixed (false, x)
      simp only [contrast, same, sub_self]
    · intro fixed
      have yes : ∀ x, f (true, flip n j x) = f (true, x) := by
        intro x
        simpa [flip] using fixed (true, x)
      have no : ∀ x, f (false, flip n j x) = f (false, x) := by
        intro x
        simpa [flip] using fixed (false, x)
      simp [contrast, ih j (fun x => f (true, x)) yes, ih j (fun x => f (false, x)) no]

/-- Strictly correct parity rankings have a strictly positive full contrast. -/
theorem correct_parity_positive_contrast (n : ℕ) (f : Cube n → ℝ)
    (correct : ∀ x, 0 < orientation n x * f x) : 0 < contrast n f := by
  induction n with
  | zero => simpa [orientation, contrast] using correct ()
  | succ n ih =>
    have positive := ih (fun x => f (true, x)) (by intro x; simpa [orientation] using correct (true, x))
    have negative := ih (fun x => -f (false, x)) (by
      intro x
      simpa [orientation, mul_neg, neg_mul] using correct (false, x))
    rw [contrast_neg] at negative
    simp only [contrast]
    linarith

theorem lower_order_sum_zero_contrast {I : Type*} (n : ℕ) (terms : Finset I)
    (f : I → Cube n → ℝ) (lower : ∀ t ∈ terms, ∃ i : Fin n, ∀ x, f t (flip n i x) = f t x) :
    contrast n (fun x => ∑ t ∈ terms, f t x) = 0 := by
  rw [contrast_sum]
  exact Finset.sum_eq_zero fun t ht => by
    obtain ⟨i, ignore⟩ := lower t ht
    exact missing_cue_zero_contrast n i (f t) ignore

/-- A sum of terms that each omit at least one cue cannot implement every
    strict parity binding on the full factorial fixture. -/
theorem lower_order_terms_cannot_bind_parity {I : Type*} (n : ℕ) (terms : Finset I)
    (f : I → Cube n → ℝ) (lower : ∀ t ∈ terms, ∃ i : Fin n, ∀ x, f t (flip n i x) = f t x) :
    ¬ ∀ x, 0 < orientation n x * ∑ t ∈ terms, f t x := by
  intro correct
  have gain := correct_parity_positive_contrast n (fun x => ∑ t ∈ terms, f t x) correct
  rw [lower_order_sum_zero_contrast n terms f lower] at gain
  exact (lt_irrefl 0) gain

/-- The complete signed interaction realizes the parity ranking on every view. -/
theorem full_interaction_binds_parity (n : ℕ) (x : Cube n) :
    orientation n x * orientation n x = 1 := by
  induction n with
  | zero => simp [orientation]
  | succ n ih =>
    by_cases first : x.1 = true
    · simp [orientation, first, ih x.2]
    · simp [orientation, first, ih x.2]

noncomputable def average : (n : ℕ) → (Cube n → ℝ) → ℝ
  | 0, f => f ()
  | n + 1, f => (average n (fun x => f (true, x)) + average n (fun x => f (false, x))) / 2

theorem average_mono (n : ℕ) (f g : Cube n → ℝ) (h : ∀ x, f x ≤ g x) :
    average n f ≤ average n g := by
  induction n with
  | zero => exact h ()
  | succ n ih =>
    simp only [average]
    exact div_le_div_of_nonneg_right (add_le_add (ih _ _ fun x => h (true,x))
      (ih _ _ fun x => h (false,x))) (by norm_num)

theorem average_affine (n : ℕ) (f : Cube n → ℝ) (offset slope : ℝ) :
    average n (fun x => offset + slope * f x) = offset + slope * average n f := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [average, ih]; ring

theorem average_signed_margin_eq_contrast (n : ℕ) (f : Cube n → ℝ) :
    average n (fun x => orientation n x * f x) = contrast n f / (2 : ℝ) ^ n := by
  induction n with
  | zero => simp [average, contrast, orientation]
  | succ n ih =>
    have yes : (fun x : Cube n => orientation (n+1) (true,x) * f (true,x)) =
        fun x => orientation n x * f (true,x) := by funext x; simp [orientation]
    have no : (fun x : Cube n => orientation (n+1) (false,x) * f (false,x)) =
        fun x => orientation n x * (-f (false,x)) := by funext x; simp [orientation]
    simp only [average, contrast, yes, no, ih, contrast_neg, pow_succ]
    field_simp
    ring

/-- A global affine lower bound on the logistic margin loss. -/
theorem logistic_affine_lower (margin : ℝ) :
    Real.log 2 - margin / 2 ≤ Real.log (1 + Real.exp (-margin)) := by
  have exp_square : Real.exp (-margin) = Real.exp (-margin / 2) ^ 2 := by
    rw [pow_two, ← Real.exp_add]
    congr 1
    ring
  calc
    Real.log 2 - margin / 2 = Real.log (2 * Real.exp (-margin / 2)) := by
      rw [Real.log_mul (by norm_num) (Real.exp_ne_zero _), Real.log_exp]
      ring
    _ ≤ Real.log (1 + Real.exp (-margin)) := by
      apply Real.log_le_log (by positivity)
      rw [exp_square]
      nlinarith [sq_nonneg (Real.exp (-margin / 2) - 1)]

/-- Without the full interaction, mean logistic loss cannot beat the zero-score
    baseline on the balanced full-factorial parity problem. -/
theorem lower_order_logloss_floor {I : Type*} (n : ℕ) (terms : Finset I)
    (f : I → Cube n → ℝ) (lower : ∀ t ∈ terms, ∃ i : Fin n, ∀ x, f t (flip n i x) = f t x) :
    Real.log 2 ≤ average n (fun x => Real.log (1 + Real.exp (-(orientation n x * ∑ t ∈ terms, f t x)))) := by
  let margin : Cube n → ℝ := fun x => orientation n x * ∑ t ∈ terms, f t x
  have zero : average n margin = 0 := by
    dsimp only [margin]
    rw [average_signed_margin_eq_contrast, lower_order_sum_zero_contrast n terms f lower, zero_div]
  have bound := average_mono n (fun x => Real.log 2 + (-1/2) * margin x)
    (fun x => Real.log (1 + Real.exp (-(margin x)))) (by intro x; linarith [logistic_affine_lower (margin x)])
  rwa [average_affine, zero, mul_zero, add_zero] at bound

end KAM.InteractionOrder
