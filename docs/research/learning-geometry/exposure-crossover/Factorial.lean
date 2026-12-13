import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! Fix an endpoint, seed and evaluation source. False is A and true is B.
Axes are own-source training assignment, other-source training assignment
and evaluation cohort. Each entry is original NLL minus perturbed NLL. -/
namespace ExposureFactorial
noncomputable section

abbrev Scores := Bool → Bool → Bool → ℝ
abbrev Table := Bool → Bool → ℝ

def contrast (s : Scores) : Table := fun i j => s i j false - s i j true
def mean (d : Table) :=
  (d false false + d false true + d true false + d true true)/4
def own (d : Table) :=
  (d false false + d false true - d true false - d true true)/4
def other (d : Table) :=
  (d false false - d false true + d true false - d true true)/4
def ownAt (d : Table) (j : Bool) := (d false j - d true j)/2
def otherAt (d : Table) (i : Bool) := (d i false - d i true)/2
def interaction (d : Table) := ownAt d false - ownAt d true
def joint (d : Table) := (d false false - d true true)/2
def crossed (d : Table) := (d false true - d true false)/2
def sign (b : Bool) : ℝ := if b then -1 else 1

/-- Familiar less excluded on the original two joint-swap rows. -/
def oldGap (s : Scores) :=
  (s false false false + s true true true)/2 -
  (s false false true + s true true false)/2

theorem original (s : Scores) : oldGap s = joint (contrast s) := by
  unfold oldGap joint contrast
  ring

theorem decomposition (d : Table) : joint d = own d + other d := by
  unfold joint own other
  ring

theorem opposite_diagonal (d : Table) : crossed d = own d - other d := by
  unfold crossed own other
  ring

theorem identify (d : Table) :
    own d = (joint d + crossed d)/2 ∧ other d = (joint d - crossed d)/2 := by
  rw [decomposition, opposite_diagonal]
  constructor <;> ring

theorem own_average (d : Table) : own d = (ownAt d false + ownAt d true)/2 := by
  unfold own ownAt
  ring

theorem other_average (d : Table) :
    other d = (otherAt d false + otherAt d true)/2 := by
  unfold other otherAt
  ring

theorem interaction_symmetry (d : Table) :
    interaction d = otherAt d false - otherAt d true := by
  unfold interaction ownAt otherAt
  ring

theorem interaction_diagonals (d : Table) :
    interaction d = (d false false + d true true)/2 -
                    (d false true + d true false)/2 := by
  unfold interaction ownAt
  ring

theorem conditional_own (d : Table) (j : Bool) :
    ownAt d j = own d + sign j * interaction d / 2 := by
  cases j <;> simp [ownAt, own, sign, interaction] <;> ring

theorem conditional_other (d : Table) (i : Bool) :
    otherAt d i = other d + sign i * interaction d / 2 := by
  cases i <;> simp [otherAt, other, sign, interaction, ownAt] <;> ring

/-- The registered interaction is double the coefficient of the sign product. -/
theorem inverse (d : Table) (i j : Bool) :
    d i j = mean d + sign i * own d + sign j * other d +
            sign i * sign j * interaction d / 2 := by
  cases i <;> cases j <;> simp [mean, sign, own, other, interaction, ownAt] <;> ring

/-- An arbitrary model-specific level and a fixed cohort difficulty never
affect the three assignment contrasts. -/
theorem cancel_levels (s : Scores) (model : Table) (panel : Bool → ℝ) :
    let t := contrast (fun i j p => s i j p + model i j + panel p)
    own t = own (contrast s) ∧ other t = other (contrast s) ∧
      interaction t = interaction (contrast s) := by
  simp only [contrast, own, other, interaction, ownAt]
  exact ⟨by ring,by ring,by ring⟩

/-- Additive shifts to the already differenced table do not create interaction. -/
theorem cancel_additive (d : Table) (a b : Bool → ℝ) :
    interaction (fun i j => d i j + a i + b j) = interaction d := by
  unfold interaction ownAt
  ring

theorem additive_iff (d : Table) :
    interaction d = 0 ↔ ∃ a b : Bool → ℝ, ∀ i j, d i j = a i + b j := by
  constructor
  · intro h
    refine ⟨fun i => mean d + sign i * own d, fun j => sign j * other d, ?_⟩
    intro i j
    simpa [h] using inverse d i j
  · rintro ⟨a,b,h⟩
    unfold interaction ownAt
    simp only [h]
    ring

/-- Arbitrary main effect of own-source assignment and arbitrary interaction
can agree with both original rows, even if their individual scores are fixed. -/
theorem unobserved_off_diagonal (s : Scores) (u w : ℝ) :
    ∃ t : Scores, (∀ i p, t i i p = s i i p) ∧
      own (contrast t) = u ∧ interaction (contrast t) = w ∧
      other (contrast t) = oldGap s - u := by
  let x := contrast s false false
  let y := contrast s true true
  let t : Scores := fun i j p =>
    if i = j then s i j p
    else if p then 0 else if i then x - 2 * u - w else y + 2 * u - w
  refine ⟨t, ?_, ?_, ?_, ?_⟩
  · intro i p
    simp [t]
  all_goals simp [own, other, oldGap, interaction, ownAt, contrast, t, x, y]; ring

theorem linearity (d e : Table) (a b : ℝ) :
    let t := fun i j => a*d i j + b*e i j
    own t = a*own d + b*own e ∧ other t = a*other d + b*other e ∧
      interaction t = a*interaction d + b*interaction e := by
  simp only [own, other, interaction, ownAt]
  exact ⟨by ring,by ring,by ring⟩

#print axioms original
#print axioms decomposition
#print axioms opposite_diagonal
#print axioms identify
#print axioms own_average
#print axioms other_average
#print axioms interaction_symmetry
#print axioms interaction_diagonals
#print axioms conditional_own
#print axioms conditional_other
#print axioms inverse
#print axioms cancel_levels
#print axioms cancel_additive
#print axioms additive_iff
#print axioms unobserved_off_diagonal
#print axioms linearity
end
end ExposureFactorial
