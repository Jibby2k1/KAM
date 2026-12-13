import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Two adaptation blocks with two possible pools and three evaluation panels.
False selects A, true selects B. An entry is a mean cost, lower is better. -/
namespace Exposure
noncomputable section
inductive Panel where
  | A | B | H
open Panel
abbrev Loss := Bool → Bool → Panel → ℝ

def R (l : Loss) :=
  (l true false A - l false false A + (l false true B - l true true B)) / 2

def U (l : Loss) :=
  (l true false H - l false false H + (l false true H - l true true H)) / 2

def D (l : Loss) := R l - U l

/-- Same paths and signs, evaluated on the adaptation panel absent from the final block. -/
def C (l : Loss) :=
  (l true false B - l false false B + (l false true A - l true true A)) / 2

/-- Difference B-first minus A-first, averaged over the second block. -/
def main (l : Loss) (p : Panel) :=
  (l true false p - l false false p + (l true true p - l false true p)) / 2

/-- Mean cost for different blocks minus mean cost for identical blocks at fixed panel. -/
def interaction (l : Loss) (p : Panel) :=
  (l true false p - l false false p + (l false true p - l true true p)) / 2

def firstMismatch (l : Loss) := (main l A - main l B) / 2
def trainingInteraction (l : Loss) := (interaction l A + interaction l B) / 2

theorem fixed_A (l : Loss) (p : Panel) :
    l true false p - l false false p = main l p + interaction l p := by
  unfold main interaction
  ring

theorem fixed_B (l : Loss) (p : Panel) :
    l false true p - l true true p = -main l p + interaction l p := by
  unfold main interaction
  ring

theorem R_split (l : Loss) : R l = firstMismatch l + trainingInteraction l := by
  unfold R firstMismatch trainingInteraction
  rw [fixed_A, fixed_B]
  ring

theorem U_fixed (l : Loss) : U l = interaction l H := rfl

theorem D_split (l : Loss) :
    D l = firstMismatch l + (trainingInteraction l - interaction l H) := by
  rw [D, R_split, U_fixed]
  ring

theorem counterpanel (l : Loss) : C l = trainingInteraction l - firstMismatch l := by
  unfold C firstMismatch trainingInteraction
  rw [fixed_A, fixed_B]
  ring

theorem recover_main (l : Loss) : (R l - C l) / 2 = firstMismatch l := by
  rw [R_split, counterpanel]
  ring

theorem recover_interaction (l : Loss) : (R l + C l) / 2 = trainingInteraction l := by
  rw [R_split, counterpanel]
  ring

theorem D_counterpanel (l : Loss) :
    D l = (R l - C l) / 2 + ((R l + C l) / 2 - U l) := by
  unfold D
  ring

/-- A panel-specific path effect can be absorbed into a prefix table plus a suffix
table exactly when its interaction is zero in every panel. -/
theorem additive_iff (l : Loss) :
    (∀ p, interaction l p = 0) ↔
    ∃ f g : Bool → Panel → ℝ, ∀ i j p, l i j p = f i p + g j p := by
  constructor
  · intro h
    refine ⟨fun i p => l i false p,fun j p => l false j p - l false false p,?_⟩
    intro i j p
    cases i <;> cases j
    · ring
    · ring
    · ring
    · calc
        l true true p = l true false p + (l false true p - l false false p)
            - 2 * interaction l p := by unfold interaction; ring
        _ = _ := by rw [h]; ring
  · rintro ⟨f,g,h⟩ p
    simp only [interaction,h]
    ring

theorem linearity (l k : Loss) :
    R (l-k) = R l - R k ∧ U (l-k) = U l - U k ∧ D (l-k) = D l - D k := by
  simp only [D,R,U,Pi.sub_apply]
  exact ⟨by ring,by ring,by ring⟩

/-- A suffix effect can vary freely with the evaluation panel. A path-only cost
can change R and U equally even when it is not additive in the two blocks. -/
def perturb (l : Loss) (f g : Bool → Panel → ℝ) (h : Bool → Bool → ℝ) : Loss :=
  fun i j p => l i j p + f i p + g j p + h i j

def firstContrast (f : Bool → Panel → ℝ) :=
  (f true A - f false A - (f true B - f false B)) / 2
def pathContrast (h : Bool → Bool → ℝ) :=
  (h true false - h false false + (h false true - h true true)) / 2

theorem changed (l : Loss) (f g : Bool → Panel → ℝ) (h : Bool → Bool → ℝ) :
    R (perturb l f g h) = R l + firstContrast f + pathContrast h ∧
    U (perturb l f g h) = U l + pathContrast h ∧
    D (perturb l f g h) = D l + firstContrast f := by
  simp only [D,R,U,perturb,firstContrast,pathContrast]
  exact ⟨by ring,by ring,by ring⟩

theorem D_unchanged_iff (l : Loss) (f g : Bool → Panel → ℝ) (h : Bool → Bool → ℝ) :
    D (perturb l f g h) = D l ↔ f true A - f false A = f true B - f false B := by
  rw [(changed l f g h).2.2,add_eq_left,firstContrast,div_eq_zero_iff]
  simp [sub_eq_zero]

theorem common_cancels (l : Loss) (f : Bool → ℝ) (g : Bool → Panel → ℝ) :
    let m := fun i j p => l i j p + f i + g j p
    R m = R l ∧ U m = U l ∧ D m = D l := by
  simp only [D,R,U]
  exact ⟨by ring,by ring,by ring⟩

def prefixOnly (i : Bool) (_ : Bool) (p : Panel) : ℝ :=
  match p with
  | A => if i then 2 else 1
  | B => if i then 1 else 2
  | H => 2

def repetition (i j : Bool) (p : Panel) : ℝ :=
  match p with
  | H => 2
  | _ => if i = j then 1 else 2

def harmOnly (i j : Bool) (p : Panel) : ℝ :=
  match p with
  | H => if i = j then 2 else 1
  | _ => 2

theorem prefix_witness :
    (∀ i j k p, prefixOnly i j p = prefixOnly i k p) ∧
    (∀ p, interaction prefixOnly p = 0) ∧
    R prefixOnly = 1 ∧ U prefixOnly = 0 ∧ D prefixOnly = 1 ∧ C prefixOnly = -1 := by
  refine ⟨fun _ _ _ _ => rfl,?_,?_⟩
  · intro p
    cases p <;> norm_num [interaction,prefixOnly]
  · norm_num [D,R,U,C,prefixOnly]

theorem same_report_different_mechanism :
    R repetition = R prefixOnly ∧ U repetition = U prefixOnly ∧ D repetition = D prefixOnly ∧
    trainingInteraction repetition = 1 ∧ trainingInteraction prefixOnly = 0 ∧ C repetition = 1 := by
  norm_num [D,R,U,C,trainingInteraction,interaction,repetition,prefixOnly]

theorem harm_witness : R harmOnly = 0 ∧ U harmOnly = -1 ∧ D harmOnly = 1 := by
  norm_num [D,R,U,harmOnly]


theorem general_cancellation (l k : Loss) :
    D l = D k ↔ firstMismatch (l-k) + trainingInteraction (l-k) = interaction (l-k) H := by
  rw [← sub_eq_zero, ← (linearity l k).2.2, D_split, ← add_sub_assoc, sub_eq_zero]

theorem D_equals_interaction_gap_iff (l : Loss) :
    D l = trainingInteraction l - interaction l H ↔ main l A = main l B := by
  rw [D_split,add_eq_right,firstMismatch,div_eq_zero_iff]
  simp [sub_eq_zero]

theorem label_swap (l : Loss) :
    let m := fun i j p => l (!i) (!j) (match p with | .A => B | .B => A | .H => H)
    R m = R l ∧ U m = U l ∧ D m = D l ∧ C m = C l := by
  simp only [R,D,U,C,Bool.not_true,Bool.not_false]
  exact ⟨by ring,by ring,by ring,by ring⟩

#print axioms fixed_A
#print axioms fixed_B
#print axioms R_split
#print axioms U_fixed
#print axioms D_split
#print axioms counterpanel
#print axioms recover_main
#print axioms recover_interaction
#print axioms D_counterpanel
#print axioms additive_iff
#print axioms linearity
#print axioms changed
#print axioms D_unchanged_iff
#print axioms common_cancels
#print axioms prefix_witness
#print axioms same_report_different_mechanism
#print axioms harm_witness
#print axioms general_cancellation
#print axioms D_equals_interaction_gap_iff
#print axioms label_swap
end
end Exposure
