import Link

/-! Exact square remainders for the second moment of the inverse likelihood ratio. -/
namespace AnchorSecond
noncomputable section
open Anchor Link Real
variable {I : Type*} [Fintype I] {p c : I → ℝ}

def y (x b : ℝ) := (x+b)/(2*x+b)
def moment (p c : I → ℝ) := ∑ i, (decode p c i)^2 / p i
def residual (p c : I → ℝ) (d : ℝ) :=
  ∑ i, c i / 2 * (1 - y (p i) (c i) - d)^2

theorem pointwise {x b : ℝ} (hx : 0 ≤ x) (hb : 0 ≤ b) (d : ℝ) :
    raw x b ^ 2 / x + b / 2 * (1 - y x b - d)^2 =
    (3/2 - 2*d) * raw x b + (d-1/2)*x + (d^2/2)*b := by
  rcases hx.eq_or_lt with h|h
  · rw [← h]
    rcases hb.eq_or_lt with g|g
    · norm_num [← g,raw,y]
    · simp only [raw,y,mul_zero,zero_mul,zero_add,div_self g.ne',zero_div]
      ring
  have pos : 0 < 2*x+b := by linarith
  unfold raw y
  field_simp
  ring

theorem identity (hp : Law p) (hc : Law c) (d : ℝ) :
    moment p c * scale p c ^ 2 + residual p c d =
    (3/2 - 2*d) * scale p c + (d-1/2) + d^2/2 := by
  have h := Finset.sum_congr (s₁ := Finset.univ) rfl
    (fun i _ => pointwise (hp.nonneg i) (hc.nonneg i) d)
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, hp.total, hc.total, mul_one] at h
  have aux (i : I) :
      decode p c i ^ 2 / p i * scale p c ^ 2 = raw (p i) (c i) ^ 2 / p i := by
    have pos := positive_scale hp hc
    rw [decode, div_pow, div_mul_eq_mul_div, div_mul_cancel₀ _ (pow_ne_zero 2 pos.ne')]
  rw [moment, Finset.sum_mul]
  simp only [aux]
  exact h

theorem squares (hp : Law p) (hc : Law c) :
    (17/16 - moment p c) * scale p c ^ 2 =
    (1 - 7/4 * scale p c)^2 + residual p c (2 * scale p c - 1) := by
  linarith only [identity hp hc (2 * scale p c - 1)]

theorem bound (hp : Law p) (hc : Law c) : moment p c ≤ 17/16 := by
  have hr (d : ℝ) : 0 ≤ residual p c d :=
    Finset.sum_nonneg fun i _ => mul_nonneg (div_nonneg (hc.nonneg i) (by norm_num)) (sq_nonneg _)
  apply sub_nonneg.mp
  apply nonneg_of_mul_nonneg_left _ (pow_pos (positive_scale hp hc) 2)
  rw [squares hp hc]
  exact add_nonneg (sq_nonneg _) (hr _)

def report (a : ℝ) (b : Bool) := if b then a else 1-a
def partner (b : Bool) : ℝ := if b then 1 else 0

theorem sharp :
    Law (report (1/5)) ∧ Law partner ∧ (∀ i, 0 < report (1/5) i) ∧
    moment (report (1/5)) partner = 17/16 := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩
  · intro i
    cases i <;> norm_num [report]
  · norm_num [Fintype.sum_bool,report]
  · intro i
    cases i <;> norm_num [partner]
  · norm_num [Fintype.sum_bool,partner]
  · intro i
    cases i <;> norm_num [report]
  · norm_num [moment,decode,scale,raw,report,partner,Fintype.sum_bool]

theorem best_constant {M : ℝ} (h : ∀ p c : Bool → ℝ, Law p → Law c →
    (∀ i, 0 < p i) → moment p c ≤ M) : 17/16 ≤ M := by
  obtain ⟨hp,hc,pos,e⟩ := sharp
  exact e.symm.trans_le (h _ _ hp hc pos)

theorem exp_secant {h : ℝ} (h0 : 0 ≤ h) (h1 : h ≤ 1) (z : ℝ) :
    exp (h*z) ≤ (1-h) + h * exp z := by
  have tan (u : ℝ) : (u - h*z + 1) * exp (h*z) ≤ exp u := by
    have ht := mul_le_mul_of_nonneg_right (add_one_le_exp (u-h*z)) (exp_pos (h*z)).le
    rwa [← exp_add, sub_add_cancel] at ht
  have a := mul_le_mul_of_nonneg_left (tan 0) (sub_nonneg.mpr h1)
  rw [exp_zero] at a
  linarith only [a, mul_le_mul_of_nonneg_left (tan z) h0]

def mass (p c : I → ℝ) (h : ℝ) :=
  ∑ i, decode p c i * exp (h * log (decode p c i / p i))

theorem finite_step (hp : Law p) (hc : Law c) (pos : ∀ i, 0 < p i)
    {h : ℝ} (h0 : 0 ≤ h) (h1 : h ≤ 1) :
    mass p c h ≤ exp (h * log (17/16)) := by
  let q := decode p c
  have hq : Law q := decode_valid hp hc
  have each (i : I) :
      q i * exp (h * log (q i / p i)) / exp (h * log (17/16)) ≤
        (1-h)*q i + (h/(17/16))*((q i)^2 / p i) := by
    have qp : 0 < q i := (decode_support hp hc i).mpr (pos i)
    have pp := pos i
    have t := mul_le_mul_of_nonneg_left
      (exp_secant h0 h1 (log (q i / p i) - log (17/16))) qp.le
    rw [mul_sub h,exp_sub,exp_sub,exp_log (div_pos qp pp),exp_log (by norm_num : (0:ℝ)<17/16)] at t
    rw [mul_div_assoc]
    exact t.trans_eq (by ring)
  have sum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => each i)
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum,hq.total,mul_one] at sum
  apply (div_le_one (exp_pos (h*log (17/16)))).mp
  rw [mass,div_eq_mul_inv,Finset.sum_mul]
  simp only [← div_eq_mul_inv]
  refine sum.trans ?_
  have mul := mul_le_mul_of_nonneg_left (bound hp hc) (by positivity : 0 ≤ h / (17/16))
  change (1-h) + h/(17/16) * moment p c ≤ 1
  linarith only [mul]

def tilted (p c : I → ℝ) (h : ℝ) (i : I) :=
  decode p c i * exp (h * log (decode p c i / p i)) / mass p c h

theorem gain (hp : Law p) (hc : Law c) (pos : ∀ i, 0 < p i)
    {h : ℝ} (h0 : 0 ≤ h) (h1 : h ≤ 1) (i : I) :
    h * (log (decode p c i / p i) - log (17/16)) ≤
      log (tilted p c h i) - log (decode p c i) := by
  have qp (j : I) : 0 < decode p c j := (decode_support hp hc j).mpr (pos j)
  have d : 0 < mass p c h :=
    Finset.sum_pos (fun j _ => mul_pos (qp j) (exp_pos _)) ⟨i,Finset.mem_univ i⟩
  have t := log_le_log d (finite_step hp hc pos h0 h1)
  rw [log_exp] at t
  rw [tilted,log_div (mul_pos (qp i) (exp_pos _)).ne' d.ne',
    log_mul (qp i).ne' (exp_pos _).ne',log_exp]
  linarith only [t]

end
end AnchorSecond
#print axioms AnchorSecond.pointwise
#print axioms AnchorSecond.identity
#print axioms AnchorSecond.squares
#print axioms AnchorSecond.bound
#print axioms AnchorSecond.sharp
#print axioms AnchorSecond.best_constant
#print axioms AnchorSecond.exp_secant
#print axioms AnchorSecond.finite_step
#print axioms AnchorSecond.gain
