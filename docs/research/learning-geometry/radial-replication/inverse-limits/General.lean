import Link

namespace AnchorGeneral
noncomputable section
open Anchor
variable {I : Type*} [Fintype I] {p c : I → ℝ}
variable {A k : ℝ}

def shift (A k x b : ℝ) := A*k*b/(x+k*b)
def mean (p c : I → ℝ) (A k : ℝ) := ∑ i, p i * shift A k (p i) (c i)
def ratio (p c : I → ℝ) (A k : ℝ) (i : I) :=
  (1 + shift A k (p i) (c i)) / (1 + mean p c A k)
def chi (p c : I → ℝ) (A k : ℝ) := ∑ i, p i * (ratio p c A k i - 1)^2
def ceiling (A k : ℝ) := A^2 / (4*(A+1+1/k))

theorem row {x b : ℝ} (hx : 0 ≤ x) (hb : 0 ≤ b) (hk : 0 < k) (A m : ℝ) :
    x * (shift A k x b - m)^2 + k*b * (A-shift A k x b-m/k)^2 =
      (A-2*m/k-2*m)*(x*shift A k x b) + m^2*x + (m^2/k)*b := by
  have h := mul_nonneg hk.le hb
  rcases (add_nonneg hx h).eq_or_lt with e|e
  · have hu : x = 0 := by linarith
    have hv : b = 0 := (mul_eq_zero.mp (show k*b = 0 by linarith)).resolve_left hk.ne'
    simp [hu,hv]
  unfold shift
  field_simp
  ring

theorem variance (hp : Law p) (hc : Law c) (hk : 0 < k) (A : ℝ) :
    let m := mean p c A k
    (∑ i, p i*(shift A k (p i) (c i) - m)^2) ≤ A*m - (1+1/k)*m^2 := by
  let m := mean p c A k
  have h := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
    (le_add_of_nonneg_right (mul_nonneg (mul_nonneg hk.le (hc.nonneg i))
      (sq_nonneg (A - shift A k (p i) (c i) - m/k)))).trans_eq
      (row (hp.nonneg i) (hc.nonneg i) hk A m)
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, hp.total, hc.total, mul_one] at h
  refine h.trans_eq ?_
  change (A-2*m/k-2*m)*m + m^2 + m^2/k = A*m - (1+1/k)*m^2
  ring

theorem denominator (hp : Law p) (hc : Law c) (hA : 0 ≤ A) (hk : 0 < k) :
    0 < 1 + mean p c A k := by
  have m : 0 ≤ mean p c A k := by
    apply Finset.sum_nonneg
    intro i _
    have x := hp.nonneg i
    have b := hc.nonneg i
    unfold shift
    positivity
  linarith

theorem quot_sum (v : I → ℝ) (s : ℝ) : (∑ i, v i) / s = ∑ i, v i / s := by
  simp only [div_eq_mul_inv,Finset.sum_mul]

theorem normalized (hp : Law p) (hc : Law c) (hA : 0 ≤ A) (hk : 0 < k) :
    ∑ i, p i * ratio p c A k i = 1 := by
  simp only [ratio, ← mul_div_assoc, ← quot_sum, mul_add, mul_one,
    Finset.sum_add_distrib, hp.total]
  exact div_self (denominator hp hc hA hk).ne'

theorem bound (hp : Law p) (hc : Law c) (hA : 0 ≤ A) (hk : 0 < k) :
    chi p c A k ≤ ceiling A k := by
  let m := mean p c A k
  have d := denominator hp hc hA hk
  have point (i : I) :
      ratio p c A k i - 1 = (shift A k (p i) (c i) - m)/(1+m) := by
    unfold ratio
    rw [div_sub_one d.ne']
    congr 1
    change 1 + _ - (1 + m) = _ - m
    ring
  simp only [chi,point,div_pow,← mul_div_assoc,← quot_sum]
  have h : 0 < 4*(A+1+1/k) := by positivity
  unfold ceiling
  rw [div_le_div_iff₀ (pow_pos d 2) h]
  refine (mul_le_mul_of_nonneg_right (variance hp hc hk A) h.le).trans ?_
  change (A*m - (1+1/k)*m^2) * (4*(A+1+1/k)) ≤ A^2*(1+m)^2
  linarith only [sq_nonneg (A-(A+2*(1+1/k))*m)]

theorem constant {b l : ℝ} (hb : 0 < b) (hl : 0 < l) (hl' : l < 1) :
    ceiling ((1-b)/b) (b*l/(1-l)) = l*(1-b)^2/(4*b) := by
  have e : 0 < 1-l := by linarith
  have den : (1-b)/b+1+1/(b*l/(1-l)) = 1/(b*l) := by
    field_simp
    ring
  rw [ceiling,den]
  field_simp

def binary (a : ℝ) (i : Bool) := if i then a else 1-a
def peak (A k : ℝ) := k/(1+k*(A+2))

theorem mass {b l : ℝ} (hb : 0 < b) (hl : 0 < l) (hl' : l < 1) :
    peak ((1-b)/b) (b*l/(1-l)) = b*l/(1+b*l) := by
  have e : 0 < 1-l := by linarith
  have den : 1+b*l/(1-l)*((1-b)/b+2) = (1+b*l)/(1-l) := by
    field_simp
    ring
  rw [peak,den]
  field_simp

theorem binary_law {a : ℝ} (ha : 0 ≤ a) (ha' : a ≤ 1) : Law (binary a) := by
  constructor
  · intro i
    cases i <;> simp [binary,ha,ha']
  · simp [binary]

theorem binary_chi {a : ℝ} (ha : 0 < a) (ha' : a < 1) (hA : 0 ≤ A) (hk : 0 < k) :
    chi (binary a) (binary 1) A k = a*(1-a)*(A*k)^2 / (a+k+a*A*k)^2 := by
  have zero : shift A k (1-a) 0 = 0 := by simp [shift]
  simp only [chi,ratio,mean,Fintype.sum_bool,binary,if_true,if_false,Bool.false_eq_true,
    sub_self,zero, mul_zero,add_zero]
  unfold shift
  have pos : 0 < 1-a := by linarith
  field_simp
  ring

theorem sharp (hA : 0 ≤ A) (hk : 0 < k) :
    let a := peak A k
    Law (binary a) ∧ Law (binary 1) ∧ (∀ i, 0 < binary a i) ∧
    chi (binary a) (binary 1) A k = ceiling A k := by
  have ha : 0 < peak A k := by unfold peak; positivity
  have hl : peak A k < 1 := by
    rw [peak,div_lt_iff₀ (by positivity : 0 < 1+k*(A+2))]
    nlinarith
  refine ⟨binary_law ha.le hl.le,binary_law zero_le_one le_rfl,?_,?_⟩
  · intro i
    cases i <;> simp [binary,ha,hl]
  · rw [binary_chi ha hl hA hk,peak,ceiling]
    field_simp
    ring

theorem formula {b r x z : ℝ} (hb : 0 < b) (hr : 0 < r) (hx : 0 < x) (hz : 0 ≤ z) :
    1 + shift ((1-b)/b) (b*r) x z = (1+r*(z/x))/(1+b*r*(z/x)) := by
  unfold shift
  field_simp
  ring

theorem probability_bound (hp : Law p) (hc : Law c)
    {b l : ℝ} (hb : 0 < b) (hb' : b ≤ 1) (hl : 0 < l) (hl' : l < 1) :
    chi p c ((1-b)/b) (b*l/(1-l)) ≤ l*(1-b)^2/(4*b) := by
  rw [← constant hb hl hl']
  exact bound hp hc (div_nonneg (sub_nonneg.mpr hb') hb.le)
    (div_pos (mul_pos hb hl) (sub_pos.mpr hl'))

theorem probability_sharp {b l : ℝ} (hb : 0 < b) (hb' : b ≤ 1)
    (hl : 0 < l) (hl' : l < 1) :
    let a := b*l/(1+b*l)
    Law (binary a) ∧ Law (binary 1) ∧ (∀ i, 0 < binary a i) ∧
    chi (binary a) (binary 1) ((1-b)/b) (b*l/(1-l)) = l*(1-b)^2/(4*b) := by
  rw [← mass hb hl hl',← constant hb hl hl']
  exact sharp (div_nonneg (sub_nonneg.mpr hb') hb.le)
    (div_pos (mul_pos hb hl) (sub_pos.mpr hl'))

end
end AnchorGeneral
#print axioms AnchorGeneral.row
#print axioms AnchorGeneral.variance
#print axioms AnchorGeneral.denominator
#print axioms AnchorGeneral.quot_sum
#print axioms AnchorGeneral.normalized
#print axioms AnchorGeneral.bound
#print axioms AnchorGeneral.constant
#print axioms AnchorGeneral.mass
#print axioms AnchorGeneral.binary_law
#print axioms AnchorGeneral.binary_chi
#print axioms AnchorGeneral.sharp
#print axioms AnchorGeneral.formula
#print axioms AnchorGeneral.probability_bound
#print axioms AnchorGeneral.probability_sharp
