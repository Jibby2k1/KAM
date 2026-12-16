import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Uniformization inside arbitrary finite groups. For the probabilistic
interpretation take strictly positive normalized vectors. -/
noncomputable section
open Real
namespace GroupInfo
variable {n k r : ℕ}
abbrev Vec (n : ℕ) := Fin n → ℝ
def block (g : Fin n → Fin k) (a : Fin k) :=
  Finset.univ.filter (fun i => g i = a)
def mass (g : Fin n → Fin k) (p : Vec n) (a : Fin k) :=
  ∑ i ∈ block g a, p i
def value (g : Fin n → Fin k) (p : Vec n) (a : Fin k) :=
  mass g p a / (block g a).card
def smooth (g : Fin n → Fin k) (p : Vec n) : Vec n := fun i => value g p (g i)
def entropy (p : Vec n) := -(∑ i, p i * log (p i))
def kl (p q : Vec n) := ∑ i, p i * (log (p i) - log (q i))

theorem preserves (g : Fin n → Fin k) (p : Vec n) (a : Fin k) :
    mass g (smooth g p) a = mass g p a := by
  have hh : mass g (smooth g p) a = ∑ _i ∈ block g a, value g p a := by
    apply Finset.sum_congr rfl
    intro i hi
    rw [smooth, (Finset.mem_filter.mp hi).2]
  rw [hh, Finset.sum_const, nsmul_eq_mul, value]
  by_cases h : block g a = ∅
  · simp [mass, h]
  exact mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr (Finset.nonempty_iff_ne_empty.mpr h)))

theorem positive (g : Fin n → Fin k) (p : Vec n) (hp : ∀ i, 0 < p i) (j : Fin n) :
    0 < smooth g p j := by
  have ne : (block g (g j)).Nonempty :=
    ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _,rfl⟩⟩
  exact div_pos (Finset.sum_pos (fun i _ => hp i) ne)
    (Nat.cast_pos.mpr (Finset.card_pos.mpr ne))

theorem idempotent (g : Fin n → Fin k) (p : Vec n) :
    smooth g (smooth g p) = smooth g p := by
  funext i
  simp only [smooth, value, preserves]

theorem regroup (g : Fin n → Fin k) (p : Vec n) (f : Vec k) :
    ∑ i, p i * f (g i) = ∑ a, mass g p a * f a := by
  unfold mass block
  simp_rw [Finset.sum_mul, Finset.sum_filter]
  rw [Finset.sum_comm]
  simp

theorem pairing (g : Fin n → Fin k) (p : Vec n) (f : Vec k) :
    ∑ i, p i * f (g i) = ∑ i, smooth g p i * f (g i) := by
  rw [regroup, regroup g (smooth g p)]
  simp_rw [preserves]

theorem normal (g : Fin n → Fin k) (p : Vec n) (sp : ∑ i, p i = 1) :
    ∑ i, smooth g p i = 1 := by
  simpa only [mul_one, sp] using (pairing g p (fun _ => 1)).symm

theorem entropy_cost (g : Fin n → Fin k) (p : Vec n) :
    kl p (smooth g p) = entropy (smooth g p) - entropy p := by
  have h : ∑ i, p i * log (smooth g p i) = ∑ i, smooth g p i * log (smooth g p i) :=
    pairing g p (fun a => log (value g p a))
  unfold kl entropy
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  rw [h]
  ring

theorem projection (g : Fin n → Fin k) (p : Vec n) (q : Vec k) :
    kl p (q ∘ g) = kl p (smooth g p) + kl (smooth g p) (q ∘ g) := by
  rw [entropy_cost]
  have h : ∑ i, p i * log ((q ∘ g) i) = ∑ i, smooth g p i * log ((q ∘ g) i) :=
    pairing g p (fun a => log (q a))
  unfold kl entropy
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  rw [h]
  ring

theorem nested (g : Fin n → Fin k) (merge : Fin k → Fin r) (p : Vec n) :
    kl p (smooth (merge ∘ g) p) = kl p (smooth g p) +
      kl (smooth g p) (smooth (merge ∘ g) p) :=
  projection g p (value (merge ∘ g) p ∘ merge)
theorem strict_kl (p q : Vec n) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) (hne : p ≠ q) : 0 < kl p q := by
  have hex : ∃ i, p i ≠ q i := by
    by_contra h
    exact hne (funext fun i => by_contradiction (fun h' => h ⟨i,h'⟩))
  obtain ⟨j,hj⟩ := hex
  calc
    0 = ∑ i, (p i - q i) := by rw [Finset.sum_sub_distrib, sp, sq, sub_self]
    _ < _ := by
      refine Finset.sum_lt_sum ?_ ⟨j, Finset.mem_univ _, ?_⟩
      · intro i _
        have h := log_le_sub_one_of_pos (div_pos (hq i) (hp i))
        rw [log_div (hq i).ne' (hp i).ne'] at h
        have hh := mul_le_mul_of_nonneg_left h (hp i).le
        rw [mul_sub (p i) (q i / p i), mul_div_cancel₀ _ (hp i).ne'] at hh
        linarith
      · have h := log_lt_sub_one_of_pos (div_pos (hq j) (hp j))
          (fun hd => hj ((div_eq_one_iff_eq (hp j).ne').mp hd).symm)
        rw [log_div (hq j).ne' (hp j).ne'] at h
        have hh := mul_lt_mul_of_pos_left h (hp j)
        rw [mul_sub (p j) (q j / p j), mul_div_cancel₀ _ (hp j).ne'] at hh
        linarith

theorem unique_best (g : Fin n → Fin k) (p : Vec n) (q : Vec k)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < (q ∘ g) i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, (q ∘ g) i = 1)
    (hne : smooth g p ≠ q ∘ g) :
    kl p (smooth g p) < kl p (q ∘ g) := by
  rw [projection g p q]
  exact lt_add_of_pos_right _ (strict_kl _ _ (positive g p hp) hq (normal g p sp) sq hne)

theorem strict_merge (g : Fin n → Fin k) (merge : Fin k → Fin r) (p : Vec n)
    (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1)
    (hne : smooth g p ≠ smooth (merge ∘ g) p) :
    entropy (smooth g p) < entropy (smooth (merge ∘ g) p) := by
  have h := unique_best g p (value (merge ∘ g) p ∘ merge) hp (positive _ p hp)
    sp (normal (merge ∘ g) p sp) hne
  change kl p (smooth g p) < kl p (smooth (merge ∘ g) p) at h
  rw [entropy_cost, entropy_cost] at h
  linarith

end GroupInfo

#print axioms GroupInfo.preserves
#print axioms GroupInfo.positive
#print axioms GroupInfo.idempotent
#print axioms GroupInfo.regroup
#print axioms GroupInfo.pairing
#print axioms GroupInfo.normal
#print axioms GroupInfo.entropy_cost
#print axioms GroupInfo.projection
#print axioms GroupInfo.nested
#print axioms GroupInfo.strict_kl
#print axioms GroupInfo.unique_best
#print axioms GroupInfo.strict_merge
