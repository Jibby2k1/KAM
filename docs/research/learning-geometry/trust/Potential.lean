import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open Finset
noncomputable section
namespace Potential

variable {K I : Type*}

def dot (S : Finset K) (x y : K → ℝ) := ∑ k ∈ S, x k * y k
def ip (S : Finset K) (x : K → ℝ) := dot S x x
def blend (P V : K → ℝ) (a : ℝ) := fun k => P k + a * (V k - P k)
def brier (S : Finset K) (Y P : K → ℝ) := ip S (Y - P)
def gain (S : Finset K) (Y P V : K → ℝ) (a : ℝ) :=
  brier S Y P - brier S Y (blend P V a)
def quad (A B a : ℝ) := 2*a*A - a^2*B

theorem geometry (S : Finset K) (P V : K → ℝ) :
    ip S (V - P) = ip S P + ip S V - 2*dot S P V := by
  unfold ip dot
  rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun k _ => by simp only [Pi.sub_apply]; ring

theorem row (S : Finset K) (Y P V : K → ℝ) (a : ℝ) :
    gain S Y P V a = quad (dot S (Y - P) (V - P)) (ip S (V - P)) a := by
  unfold gain brier ip dot quad
  rw [← sum_sub_distrib, mul_sum, mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl fun k _ => by simp only [Pi.sub_apply, blend]; ring

def align (T : Finset I) (S : Finset K) (Y P V : I → K → ℝ) :=
  ∑ i ∈ T, dot S (Y i - P i) (V i - P i)
def energy (T : Finset I) (S : Finset K) (P V : I → K → ℝ) :=
  ∑ i ∈ T, ip S (V i - P i)

theorem pooled (T : Finset I) (S : Finset K) (Y P V : I → K → ℝ) (a : ℝ) :
    ∑ i ∈ T, gain S (Y i) (P i) (V i) a =
      quad (align T S Y P V) (energy T S P V) a := by
  simp only [row, align, energy, quad, mul_sum, sum_sub_distrib]

theorem energy_nonneg (T : Finset I) (S : Finset K) (P V : I → K → ℝ) :
    0 ≤ energy T S P V :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => mul_self_nonneg _

variable {A B a : ℝ}

theorem square (h : 0 < B) (A a : ℝ) :
    quad A B a = A^2 / B - B*(a-A/B)^2 := by
  unfold quad
  field_simp
  ring

def clip (A B : ℝ) := max 0 (min 1 (A/B))

theorem feasible (A B : ℝ) : clip A B ∈ Set.Icc (0:ℝ) 1 :=
  ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩

theorem zero_end (h : 0 < B) (ha : A ≤ 0) : clip A B = 0 := by
  exact max_eq_left ((min_le_right _ _).trans (div_nonpos_of_nonpos_of_nonneg ha h.le))

theorem one_end (h : 0 < B) (ha : B ≤ A) : clip A B = 1 := by
  unfold clip
  rw [min_eq_left ((le_div_iff₀ h).mpr (by simpa using ha)), max_eq_right zero_le_one]

theorem interior (h : 0 < B) (hl : 0 ≤ A) (hu : A ≤ B) : clip A B = A/B := by
  unfold clip
  rw [min_eq_right ((div_le_iff₀ h).mpr (by simpa using hu)), max_eq_right (div_nonneg hl h.le)]

theorem strict_opt (h : 0 < B) (ha : a ∈ Set.Icc (0:ℝ) 1) (hne : a ≠ clip A B) :
    quad A B a < quad A B (clip A B) := by
  by_cases hl : A ≤ 0
  · rw [zero_end h hl] at hne ⊢
    unfold quad
    linarith [mul_nonpos_of_nonneg_of_nonpos ha.1 hl, mul_pos (sq_pos_of_ne_zero hne) h]
  by_cases hu : B ≤ A
  · rw [one_end h hu] at hne ⊢
    have hs := mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hne)) h
    have hm := mul_nonneg (sub_nonneg.mpr ha.2) (sub_nonneg.mpr hu)
    unfold quad
    linarith
  · rw [interior h (le_of_not_ge hl) (le_of_not_ge hu)] at hne ⊢
    rw [square h, square h, sub_self]
    linarith [mul_pos h (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))]

theorem pooled_opt (T : Finset I) (S : Finset K) (Y P V : I → K → ℝ)
    (hb : 0 < energy T S P V) (ha : a ∈ Set.Icc (0:ℝ) 1)
    (hne : a ≠ clip (align T S Y P V) (energy T S P V)) :
    ∑ i ∈ T, gain S (Y i) (P i) (V i) a <
    ∑ i ∈ T, gain S (Y i) (P i) (V i) (clip (align T S Y P V) (energy T S P V)) := by
  rw [pooled, pooled]
  exact strict_opt hb ha hne

theorem zero_energy (T : Finset I) (S : Finset K) (Y P V : I → K → ℝ)
    (hz : energy T S P V = 0) (a : ℝ) :
    ∑ i ∈ T, gain S (Y i) (P i) (V i) a = 0 := by
  have hi : ∀ i ∈ T, ip S (V i - P i) = 0 :=
    (sum_eq_zero_iff_of_nonneg (fun _ _ => sum_nonneg (fun _ _ => mul_self_nonneg _))).mp hz
  have ha : align T S Y P V = 0 := by
    refine sum_eq_zero ?_
    intro i h
    have hk : ∀ k ∈ S, (V i - P i) k * (V i - P i) k = 0 :=
      (sum_eq_zero_iff_of_nonneg (fun _ _ => mul_self_nonneg _)).mp (hi i h)
    refine sum_eq_zero ?_
    intro k h'
    have he := (mul_eq_zero.mp (hk k h')).elim id id
    rw [he, mul_zero]
  rw [pooled, ha, hz]
  simp [quad]

theorem positive_iff (ha : 0 < a) (A B : ℝ) : 0 < quad A B a ↔ a*B < 2*A := by
  have h : quad A B a = a*(2*A-a*B) := by unfold quad; ring
  rw [h, mul_pos_iff_of_pos_left ha, sub_pos]

def pair (p : ℝ) : Fin 2 → ℝ := fun i => if i = 0 then p else 1-p
def entropy (p : ℝ) := -(p*Real.log p + (1-p)*Real.log (1-p))

theorem binary :
    ip univ (pair (3/4)) = 5/8 ∧ ip univ (pair (1/4)) = 5/8 ∧
    entropy (3/4) = entropy (1/4) ∧
    gain univ (pair 1) (pair (1/2)) (pair (3/4)) (1/2) = 7/32 ∧
    gain univ (pair 1) (pair (1/2)) (pair (1/4)) (1/2) = -9/32 := by
  norm_num [gain, brier, ip, dot, Fin.sum_univ_two, blend, pair, entropy]
  ring

end Potential

#print axioms Potential.geometry
#print axioms Potential.row
#print axioms Potential.pooled
#print axioms Potential.energy_nonneg
#print axioms Potential.square
#print axioms Potential.feasible
#print axioms Potential.zero_end
#print axioms Potential.one_end
#print axioms Potential.interior
#print axioms Potential.strict_opt
#print axioms Potential.pooled_opt
#print axioms Potential.zero_energy
#print axioms Potential.positive_iff
#print axioms Potential.binary
