import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Finset.Prod
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

open Finset Real
noncomputable section
namespace Roles
variable {I : Type*}

abbrev MatrixOn (I : Type*) := I → I → ℝ
abbrev Term (I : Type*) := I → I → I → I → ℝ

def sigmoid (x : ℝ) := exp x / (1 + exp x)

theorem sigmoid_reverse (x : ℝ) : sigmoid (-x) = 1 - sigmoid x := by
  rw [sigmoid, sigmoid, exp_neg]
  have h := exp_pos x
  have hh : 0 < 1 + exp x := by linarith
  have h' : 0 < 1 + (exp x)⁻¹ := add_pos zero_lt_one (inv_pos.mpr h)
  field_simp
  ring

def odds (s : MatrixOn I) (q r a b : I) := s q a + s r b - s q b - s r a
def prob (s : MatrixOn I) (q r a b : I) := sigmoid (odds s q r a b)
def query (s g : MatrixOn I) (q r a b : I) :=
  (prob s q r a b - 1 / 2) * (g q a - g q b)
def reference (s g : MatrixOn I) (q r a b : I) :=
  (prob s q r a b - 1 / 2) * (g r b - g r a)

theorem probability_swap (s : MatrixOn I) (q r a b : I) :
    prob s r q a b = 1 - prob s q r a b := by
  have h : odds s r q a b = -odds s q r a b := by unfold odds; ring
  rw [prob, prob, h, sigmoid_reverse]

theorem exchange_roles (s g : MatrixOn I) (q r a b : I) :
    query s g r q a b = reference s g q r a b := by
  rw [query, reference, probability_swap]
  ring

theorem candidate_order (s g : MatrixOn I) (q r a b : I) :
    query s g q r b a = query s g q r a b := by
  have h : odds s q r b a = -odds s q r a b := by unfold odds; ring
  rw [query, query, prob, prob, h, sigmoid_reverse]
  ring

variable [LinearOrder I]

def pairs (s : Finset I) := (s ×ˢ s).filter (fun x => x.1 < x.2)

theorem pair_count (s : Finset I) :
    (pairs s).card + (pairs s).card = s.card * (s.card - 1) := by
  have h : (pairs s).card = ∑ i ∈ s, ∑ j ∈ s, if i < j then 1 else 0 := by
    calc
      _ = ∑ _p ∈ pairs s, (1 : ℕ) := by simp
      _ = _ := by rw [pairs, sum_filter, sum_product]
  have rev : (pairs s).card = ∑ i ∈ s, ∑ j ∈ s, if j < i then 1 else 0 := by
    rw [h, sum_comm]
  calc
    _ = (∑ i ∈ s, ∑ j ∈ s, if i < j then 1 else 0) +
        (∑ i ∈ s, ∑ j ∈ s, if j < i then 1 else 0) := congrArg₂ (· + ·) h rev
    _ = ∑ _i ∈ s, (s.card - 1) := by
      rw [← sum_add_distrib]
      apply sum_congr rfl
      intro i hi
      rw [← sum_add_distrib, ← card_erase_of_mem hi]
      have er : s.erase i = s.filter (fun j => j ≠ i) := by ext j; simp [and_comm]
      rw [er, ← show (∑ _j ∈ s.filter (fun j => j ≠ i), (1 : ℕ)) =
        (s.filter (fun j => j ≠ i)).card by simp, sum_filter]
      apply sum_congr rfl
      intro j _
      rcases lt_trichotomy i j with hij|hij|hij
      · simp [hij, not_lt.mpr hij.le, hij.ne']
      · simp [hij]
      · simp [hij, not_lt.mpr hij.le, hij.ne]
    _ = _ := by simp

def arrangements (n : ℕ) := (n-1) * (((n-2) * (n-3)) / 2)

theorem uniform_count (s : Finset I) (q : I) (hq : q ∈ s) :
    ∑ r ∈ s.erase q, (pairs ((s.erase q).erase r)).card = arrangements s.card := by
  calc
    _ = ∑ _r ∈ s.erase q, (s.card-2)*(s.card-3)/2 := by
      apply sum_congr rfl
      intro r hr
      have h := pair_count ((s.erase q).erase r)
      rw [card_erase_of_mem hr, card_erase_of_mem hq] at h
      simp only [Nat.sub_sub] at h
      change _ + _ = (s.card - 2) * (s.card - 3) at h
      rw [← h, ← two_mul, Nat.mul_div_cancel_left _ (by decide : 0 < 2)]
    _ = _ := by simp [arrangements, card_erase_of_mem hq]

def candidates (s : Finset I) (x : I × I) := pairs ((s.erase x.1).erase x.2)
def total (s : Finset I) (f : Term I) :=
  ∑ x ∈ s.offDiag, ∑ y ∈ candidates s x, f x.1 x.2 y.1 y.2

theorem candidates_swap (s : Finset I) (x : I × I) :
    candidates s x.swap = candidates s x := by
  have h : (s.erase x.2).erase x.1 = (s.erase x.1).erase x.2 := by
    ext i
    simp only [mem_erase, and_left_comm]
  exact congrArg pairs h

theorem total_swap (s : Finset I) (f : Term I) :
    total s (fun q r => f r q) = total s f := by
  have closed : ∀ x ∈ s.offDiag, Prod.swap x ∈ s.offDiag := by
    intro x hx
    obtain ⟨ha,hb,hne⟩ := mem_offDiag.mp hx
    exact mem_offDiag.mpr ⟨hb,ha,hne.symm⟩
  unfold total
  apply sum_nbij' Prod.swap Prod.swap closed closed (fun _ _ => rfl) (fun _ _ => rfl)
  intro x _
  rw [candidates_swap]
  rfl

theorem total_roles (c : Finset I) (s g : MatrixOn I) :
    total c (query s g) = total c (reference s g) := by
  have h : (fun q r => query s g r q) = reference s g := by
    funext q r a b
    exact exchange_roles s g q r a b
  rw [← h, total_swap]

#print axioms sigmoid_reverse
#print axioms probability_swap
#print axioms exchange_roles
#print axioms candidate_order
#print axioms pair_count
#print axioms uniform_count
#print axioms candidates_swap
#print axioms total_swap
#print axioms total_roles

end Roles
