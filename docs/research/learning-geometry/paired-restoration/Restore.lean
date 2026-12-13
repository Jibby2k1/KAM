import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

noncomputable section
namespace Restore

/-- Loss in the four conditions, evaluated on the same targets. -/
structure Loss where
  donor : ℝ
  key : ℝ
  value : ℝ
  both : ℝ

variable (x : Loss)
def kFirst := x.donor - x.key
def vFirst := x.donor - x.value
def kLast := x.value - x.both
def vLast := x.key - x.both
def joint := x.donor - x.both
def interaction := x.key + x.value - x.both - x.donor
def phiK := (kFirst x + kLast x) / 2
def phiV := (vFirst x + vLast x) / 2
def gap := phiK x - phiV x
/-- Key minus value credit, assigning each its change along a single path. -/
def pathKV := kFirst x - vLast x
def pathVK := kLast x - vFirst x

theorem paths :
    kFirst x + vLast x = joint x ∧ vFirst x + kLast x = joint x := by
  unfold kFirst vFirst kLast vLast joint
  constructor <;> ring

theorem interaction_differences :
    kLast x - kFirst x = interaction x ∧ vLast x - vFirst x = interaction x := by
  unfold kFirst vFirst kLast vLast interaction
  constructor <;> ring

theorem split_joint : joint x = kFirst x + vFirst x + interaction x := by
  unfold joint kFirst vFirst interaction
  ring

theorem split_interaction :
    phiK x = kFirst x + interaction x / 2 ∧ phiV x = vFirst x + interaction x / 2 := by
  unfold phiK phiV kFirst vFirst kLast vLast interaction
  constructor <;> ring

theorem efficiency : phiK x + phiV x = joint x := by
  unfold phiK phiV kFirst vFirst kLast vLast joint
  ring

theorem gap_formula : gap x = x.value - x.key := by
  unfold gap phiK phiV kFirst vFirst kLast vLast
  ring

theorem ranking : phiK x > phiV x ↔ x.key < x.value := by
  have h := gap_formula x
  unfold gap at h
  constructor <;> intro h' <;> linarith

theorem path_offsets :
    pathKV x = gap x - interaction x ∧ pathVK x = gap x + interaction x := by
  rw [gap_formula]
  unfold pathKV pathVK kFirst vFirst kLast vLast interaction
  constructor <;> ring

theorem stable_key_winner :
    (0 < pathKV x ∧ 0 < pathVK x) ↔ |interaction x| < gap x := by
  rw [(path_offsets x).1, (path_offsets x).2, abs_lt]
  constructor <;> rintro ⟨h1,h2⟩ <;> constructor <;> linarith

theorem stable_value_winner :
    (pathKV x < 0 ∧ pathVK x < 0) ↔ |interaction x| < -gap x := by
  rw [(path_offsets x).1, (path_offsets x).2, abs_lt]
  constructor <;> rintro ⟨h1,h2⟩ <;> constructor <;> linarith

theorem path_reversal :
    ((pathKV x < 0 ∧ 0 < pathVK x) ∨ (pathVK x < 0 ∧ 0 < pathKV x)) ↔
      |gap x| < |interaction x| := by
  rw [(path_offsets x).1, (path_offsets x).2, lt_abs, abs_lt, abs_lt]
  constructor <;> rintro (⟨h1,h2⟩|⟨h1,h2⟩)
  · left; constructor <;> linarith
  · right; constructor <;> linarith
  · left; constructor <;> linarith
  · right; constructor <;> linarith

def combine (y : Loss) (a b : ℝ) : Loss :=
  ⟨a*x.donor+b*y.donor, a*x.key+b*y.key, a*x.value+b*y.value, a*x.both+b*y.both⟩

theorem credit_linearity (y : Loss) (a b : ℝ) :
    phiK (combine x y a b) = a*phiK x + b*phiK y ∧
    phiV (combine x y a b) = a*phiV x + b*phiV y ∧
    interaction (combine x y a b) = a*interaction x + b*interaction y := by
  simp only [phiK, phiV, interaction, kFirst, vFirst, kLast, vLast, combine]
  constructor
  · ring
  · constructor <;> ring

theorem native_remainder (untouched : ℝ) :
    x.donor - untouched = phiK x + phiV x + (x.both - untouched) := by
  rw [efficiency]
  unfold joint
  ring

def exampleLoss : Loss := ⟨12,9,10,2⟩

theorem misleading_order :
    0 < kFirst exampleLoss ∧ 0 < vFirst exampleLoss ∧
    0 < kLast exampleLoss ∧ 0 < vLast exampleLoss ∧
    pathKV exampleLoss < 0 ∧ 0 < pathVK exampleLoss ∧
    phiK exampleLoss = 11/2 ∧ phiV exampleLoss = 9/2 := by
  norm_num [pathKV, pathVK, phiK, phiV, kFirst, kLast, vFirst, vLast, exampleLoss]
end Restore
#print axioms Restore.paths
#print axioms Restore.interaction_differences
#print axioms Restore.split_joint
#print axioms Restore.split_interaction
#print axioms Restore.efficiency
#print axioms Restore.gap_formula
#print axioms Restore.ranking
#print axioms Restore.path_offsets
#print axioms Restore.stable_key_winner
#print axioms Restore.stable_value_winner
#print axioms Restore.path_reversal
#print axioms Restore.credit_linearity
#print axioms Restore.native_remainder
#print axioms Restore.misleading_order
