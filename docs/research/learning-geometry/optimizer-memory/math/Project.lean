import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace Transfer
noncomputable section
variable {ι : Type*} [Fintype ι]

def ip (x y : ι → ℝ) : ℝ := ∑ i, x i * y i
def cut (x g : ι → ℝ) (a : ℝ) : ι → ℝ := fun i => x i - a * g i
def coeff (g x : ι → ℝ) := ip g x / ip g g
def proj (g x : ι → ℝ) := cut x g (coeff g x)
def gain (h x : ι → ℝ) := -ip h x

theorem swap (x y : ι → ℝ) : ip x y = ip y x := by
  unfold ip
  exact Finset.sum_congr rfl (fun i _ => mul_comm (x i) (y i))

theorem rightCut (x y g : ι → ℝ) (a : ℝ) :
    ip x (cut y g a) = ip x y - a * ip x g := by
  unfold ip cut
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun i _ => by ring)

theorem leftCut (x y g : ι → ℝ) (a : ℝ) :
    ip (cut y g a) x = ip y x - a * ip g x := by
  rw [swap, rightCut, swap x y, swap x g]

theorem nonneg (x : ι → ℝ) : 0 ≤ ip x x :=
  Finset.sum_nonneg (fun _ _ => mul_self_nonneg _)

theorem definite (x : ι → ℝ) (h : ip x x = 0) : ∀ i, x i = 0 := by
  intro i
  have z := (Finset.sum_eq_zero_iff_of_nonneg
    (s := Finset.univ) (f := fun j => x j * x j) (fun _ _ => mul_self_nonneg _)).mp h
  exact sq_eq_zero_iff.mp (by rw [sq]; exact z i (Finset.mem_univ i))

variable (g d h : ι → ℝ)

theorem trainZero (hg : 0 < ip g g) : ip g (proj g d) = 0 := by
  unfold proj coeff
  rw [rightCut, div_mul_cancel₀ _ hg.ne', sub_self]

theorem transfer : ip h (proj g d) = ip (proj g h) d := by
  unfold proj coeff
  rw [rightCut, leftCut, swap h g]
  ring

theorem energy : ip d d = ip (proj g d) (proj g d) + coeff g d ^ 2 * ip g g := by
  by_cases hg : ip g g = 0
  · unfold proj coeff
    rw [leftCut, rightCut, rightCut, hg]
    simp
  · have hz := trainZero g d (lt_of_le_of_ne (nonneg g) (Ne.symm hg))
    change ip d d = ip (cut d g (coeff g d)) (proj g d) + _
    rw [leftCut, hz, mul_zero, sub_zero]
    unfold proj coeff
    rw [rightCut, swap d g]
    field_simp
    ring

theorem closest (hg : 0 < ip g g) (x : ι → ℝ) (hx : ip g x = 0) :
    ip (cut d x 1) (cut d x 1) =
    coeff g d ^ 2 * ip g g + ip (cut (proj g d) x 1) (cut (proj g d) x 1) := by
  have hz := trainZero g d hg
  have he := energy g d
  have hc : ip (proj g d) x = ip d x := by
    unfold proj
    rw [leftCut, hx, mul_zero, sub_zero]
  rw [leftCut, rightCut, rightCut, leftCut, rightCut, rightCut, hc,
    swap x (proj g d), hc, swap x d, he]
  ring

theorem universal (hg : 0 < ip g g) :
    (∀ x, ip h (proj g x) = 0) ↔ (∃ a : ℝ, ∀ i, h i = a * g i) := by
  constructor
  · intro hz
    have h0 : ip (proj g h) (proj g h) = 0 := by
      change ip (cut h g (coeff g h)) (proj g h) = 0
      rw [leftCut, hz h, trainZero g h hg, mul_zero, sub_self]
    exact ⟨coeff g h,fun i => sub_eq_zero.mp (definite _ h0 i)⟩
  · rintro ⟨a,ha⟩ x
    have eq : ip h (proj g x) = a * ip g (proj g x) := by
      unfold ip
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun i _ => by rw [ha i, mul_assoc])
    rw [eq, trainZero g x hg, mul_zero]

theorem leakageBound (hg : 0 < ip g g) :
    ip h (proj g d) ^ 2 ≤ ip (proj g h) (proj g h) * ip (proj g d) (proj g d) := by
  let u := proj g h
  let v := proj g d
  have h0 : ip h v = ip u v := by
    change ip h v = ip (cut h g (coeff g h)) v
    rw [leftCut, trainZero g d hg, mul_zero, sub_zero]
  change ip h v ^ 2 ≤ ip u u * ip v v
  rw [h0]
  by_cases hv : ip v v = 0
  · have hv0 := definite v hv
    have z : ip u v = 0 := by simp [ip,hv0]
    rw [z,hv]
    simp
  · have h1 := mul_nonneg (nonneg (proj v u)) (nonneg v)
    have he := energy v u
    have h2 : ip u u * ip v v = ip (proj v u) (proj v u) * ip v v + ip u v ^ 2 := by
      rw [he, add_mul, swap u v]
      unfold coeff
      field_simp
    linarith

theorem sharp (hg : 0 < ip g g) :
    ip h (proj g h) ^ 2 = ip (proj g h) (proj g h) * ip (proj g h) (proj g h) := by
  have eq : ip (proj g h) (proj g h) = ip h (proj g h) := by
    change ip (cut h g (coeff g h)) (proj g h) = _
    rw [leftCut, trainZero g h hg, mul_zero, sub_zero]
  rw [eq,sq]

theorem zeroTraining (hg : ip g g = 0) : proj g d = d := by
  funext i
  simp [proj, cut, coeff, hg]

theorem uniqueNearest (hg : 0 < ip g g) (x : ι → ℝ) (hx : ip g x = 0) (hne : x ≠ proj g d) :
    ip (cut d (proj g d) 1) (cut d (proj g d) 1) < ip (cut d x 1) (cut d x 1) := by
  have hz : 0 < ip (cut (proj g d) x 1) (cut (proj g d) x 1) := by
    apply lt_of_le_of_ne (nonneg _)
    intro h0
    apply hne
    funext i
    have ht := definite _ h0.symm i
    simp only [cut, one_mul] at ht
    exact (sub_eq_zero.mp ht).symm
  rw [closest g d hg (proj g d) (trainZero g d hg), closest g d hg x hx]
  have h0 : ip (cut (proj g d) (proj g d) 1) (cut (proj g d) (proj g d) 1) = 0 := by
    simp [ip,cut]
  rw [h0]
  exact add_lt_add_left hz _

theorem gainChange : gain h (proj g d) - gain h d = coeff g d * ip h g := by
  unfold gain proj
  rw [rightCut]
  ring

theorem net (c : ι → ℝ) :
    (gain h (proj g d) + gain c (proj g d)) - (gain h d + gain c d) =
    coeff g d * (ip h g + ip c g) := by
  linarith only [gainChange g d h, gainChange g d c]

theorem sameLength (s : ℝ) :
    gain h (proj g d) - gain h (fun i => s * d i) =
    coeff g d * ip h g + (1 - s) * gain h d := by
  have eq : gain h (fun i => s * d i) = s * gain h d := by
    unfold gain ip
    rw [mul_neg, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [eq]
  linarith only [gainChange g d h]

theorem heldCert (c : ι → ℝ) (p y z e r : ℝ)
    (hp : p = gain h (proj g d) + gain c (proj g d))
    (hy : |y - p| ≤ e)
    (hz : |z - (gain h d + gain c d)| ≤ r)
    (hpos : e < p)
    (hmargin : e + r < coeff g d * (ip h g + ip c g)) :
    0 < y ∧ z < y := by
  have hy' := (abs_sub_le_iff.mp hy).2
  have hz' := (abs_sub_le_iff.mp hz).1
  constructor <;> linarith only [hy',hz',hp,hpos,hmargin,net g d h c]

theorem rounded (hg : 0 < ip g g) (v : ι → ℝ) :
    ip g v = ip g (cut v (proj g d) 1) := by
  rw [rightCut, trainZero g d hg, mul_zero, sub_zero]

-- In R², g=(1,0), d=(1,1), h=(1,1), c=(-2,-2).
def pair (a b : ℝ) : Bool → ℝ := fun i => if i then a else b

theorem reversal :
    let g := pair 1 0
    let d := pair 1 1
    let h := pair 1 1
    let c := pair (-2) (-2)
    ip g (proj g d) = 0 ∧ ip h (proj g d) = 1 ∧
    gain h (proj g d) - gain h d = 1 ∧
    gain h (proj g d) + gain c (proj g d) = 1 ∧
    gain h d + gain c d = 2 := by
  norm_num [pair, proj, cut, coeff, ip, gain, Fintype.sum_bool]

end
end Transfer
#print axioms Transfer.swap
#print axioms Transfer.rightCut
#print axioms Transfer.leftCut
#print axioms Transfer.nonneg
#print axioms Transfer.definite
#print axioms Transfer.trainZero
#print axioms Transfer.transfer
#print axioms Transfer.energy
#print axioms Transfer.closest
#print axioms Transfer.universal
#print axioms Transfer.leakageBound
#print axioms Transfer.sharp
#print axioms Transfer.zeroTraining
#print axioms Transfer.uniqueNearest
#print axioms Transfer.gainChange
#print axioms Transfer.net
#print axioms Transfer.sameLength
#print axioms Transfer.heldCert
#print axioms Transfer.rounded
#print axioms Transfer.reversal
