import Std
namespace Radius
variable {A B C D : Type}
def LocalAt (r start : Nat) (f : (Nat → A) → Nat → B) : Prop :=
  ∀ i, start ≤ i → ∀ x y, (∀ j, j ≤ i → i ≤ j + r → x j = y j) → f x i = f y i

theorem compose {f : (Nat → A) → Nat → B} {g : (Nat → B) → Nat → C}
    {r s t : Nat} (hf : LocalAt r t f) (hg : LocalAt s 0 g) :
    LocalAt (r+s) (t+s) (fun x => g (f x)) := by
  intro i hi x y same
  apply hg i (Nat.zero_le i)
  intro j hj low
  apply hf j (by omega)
  intro k hk bound
  apply same k (by omega) (by omega)

theorem twoBlocks {f : (Nat → A) → Nat → B} {g : (Nat → B) → Nat → C}
    {h : (Nat → C) → Nat → D} {r : Nat}
    (hf : LocalAt 1 8 f) (hg : LocalAt r 0 g) (hh : LocalAt r 0 h) :
    LocalAt (1+r+r) (8+r+r) (fun x => h (g (f x))) :=
  compose (compose hf hg) hh

theorem maskShort (i n : Nat) (hi : 8 ≤ i) (hn : n ≤ 4) :
    (0 < n ∧ 2*n ≤ i) ↔ 0 < n := by omega

theorem embed {f : (Nat → A) → Nat → B} (a : A → A → Prop)
    (count : (Nat → A) → Nat → Nat) (pool : Nat → A → A → Prop → B)
    (bound : ∀ x i, count x i ≤ 4)
    (positive : ∀ x i, 8 ≤ i → (0 < count x i ↔ a (x i) (x (i-1))))
    (form : ∀ x i, f x i = pool i (x i) (x (i-1)) (0 < count x i ∧ 2 * count x i ≤ i)) :
    LocalAt 1 8 f := by
  intro i hi x y same
  rw [form, form, maskShort i _ hi (bound x i), maskShort i _ hi (bound y i),
      positive x i hi, positive y i hi, same i (by omega) (by omega),
      same (i-1) (by omega) (by omega)]

theorem six {f : (Nat → A) → Nat → B} {g : (Nat → B) → Nat → C}
    {h : (Nat → C) → Nat → D} (hf : LocalAt 1 8 f)
    (hg : LocalAt 2 0 g) (hh : LocalAt 2 0 h) :
    LocalAt 5 12 (fun x => h (g (f x))) := twoBlocks hf hg hh

theorem thirtyTwo {f : (Nat → A) → Nat → B} {g : (Nat → B) → Nat → C}
    {h : (Nat → C) → Nat → D} (hf : LocalAt 1 8 f)
    (hg : LocalAt 15 0 g) (hh : LocalAt 15 0 h) :
    LocalAt 31 38 (fun x => h (g (f x))) := twoBlocks hf hg hh
#print axioms compose
#print axioms twoBlocks
#print axioms maskShort
#print axioms embed
#print axioms six
#print axioms thirtyTwo
end Radius
