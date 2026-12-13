import Tight

/-! Sharp fixed-range bound on symmetric relative entropy after logit edits. -/
namespace ClampStability
noncomputable section
open Real
variable {I : Type*} [Fintype I] [Nonempty I]

theorem pair_odds {z v : I → ℝ} {a b : ℝ}
    (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) (i j : I) :
    prob z i * prob v j ≤ exp (b-a) * (prob v i * prob z j) := by
  have pi := prob_pos z i
  have pj := prob_pos z j
  have qi := prob_pos v i
  have qj := prob_pos v j
  have hi := log_ratio z v i
  have hj := log_ratio z v j
  rw [log_div pi.ne' qi.ne', loss_eq, loss_eq] at hi
  rw [log_div pj.ne' qj.ne', loss_eq, loss_eq] at hj
  apply (log_le_log_iff (mul_pos pi qj) (mul_pos (exp_pos _) (mul_pos qi pj))).mp
  rw [log_mul pi.ne' qj.ne', log_mul (exp_pos _).ne' (mul_pos qi pj).ne',
    log_exp, log_mul qi.ne' pj.ne']
  linarith [(h i).1, (h j).2]

theorem block_odds {z v : I → ℝ} {a b : ℝ}
    (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) (A B : Finset I) :
    (∑ i ∈ A, prob z i) * (∑ j ∈ B, prob v j) ≤
    exp (b-a) * ((∑ i ∈ A, prob v i) * (∑ j ∈ B, prob z j)) := by
  rw [Finset.sum_mul_sum, Finset.sum_mul_sum, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun j _ => pair_odds h i j

theorem mass_bound {p q d : ℝ} (hp : p ≤ 1) (hq : 0 ≤ q) (hd : 0 ≤ d)
    (h : p * (1-q) ≤ exp d * (q * (1-p))) :
    p - q ≤ (exp (d/2)-1)/(exp (d/2)+1) := by
  have he := one_le_exp hd
  have ht : (1+(p-q))^2 ≤ exp d * (1-(p-q))^2 := by
    have hsq := mul_nonneg (sub_nonneg.mpr he) (sq_nonneg (q-(1-p)))
    nlinarith only [hsq,h]
  have hpos : 0 ≤ exp (d/2)*(1-(p-q)) := mul_nonneg (exp_pos _).le (by linarith)
  have hr : (exp (d/2))^2 = exp d := by rw [pow_two, ← exp_add, add_halves]
  rw [← hr, ← mul_pow] at ht
  have hlin : 1+(p-q) ≤ exp (d/2)*(1-(p-q)) := by nlinarith only [ht,hpos]
  rw [le_div_iff₀ (by linarith [exp_pos (d/2)] : 0 < exp (d/2)+1)]
  linarith

def envelope (d : ℝ) : ℝ := d * ((exp (d/2)-1)/(exp (d/2)+1))

theorem kl_envelope {z v : I → ℝ} {a b : ℝ}
    (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) :
    kl z v + kl v z ≤ envelope (b-a) := by
  let F := fun i => prob v i ≤ prob z i
  let A := Finset.univ.filter F
  let B := Finset.univ.filter (fun i => ¬F i)
  have split (f : I → ℝ) : (∑ i ∈ A, f i) + (∑ j ∈ B, f j) = ∑ i, f i :=
    Finset.sum_filter_add_sum_filter_not _ F _
  have right (x : I → ℝ) : (∑ j ∈ B, prob x j) = 1 - (∑ i ∈ A, prob x i) := by
    have hu := split (prob x)
    rw [prob_sum] at hu
    linarith
  have hd : 0 ≤ b-a := by
    obtain ⟨i⟩ := (inferInstance : Nonempty I)
    linarith [(h i).1, (h i).2]
  have hp : (∑ i ∈ A, prob z i) ≤ 1 := by
    have hB : 0 ≤ ∑ j ∈ B, prob z j :=
      Finset.sum_nonneg (fun i _ => (prob_pos z i).le)
    rw [right] at hB
    linarith
  have hq : 0 ≤ ∑ i ∈ A, prob v i :=
    Finset.sum_nonneg (fun i _ => (prob_pos v i).le)
  have ho := block_odds h A B
  rw [right, right] at ho
  have ht := mass_bound hp hq hd ho
  let f := fun i => (prob z i - prob v i) * (b - (v i - z i))
  have hB : (∑ j ∈ B, f j) ≤ 0 := by
    apply Finset.sum_nonpos
    intro j hj
    have hj' : ¬ prob v j ≤ prob z j := (Finset.mem_filter.mp hj).2
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (lt_of_not_ge hj').le)
      (sub_nonneg.mpr (h j).2)
  have hA : (∑ i ∈ A, f i) ≤ ∑ i ∈ A, (prob z i - prob v i)*(b-a) := by
    apply Finset.sum_le_sum
    intro i hi
    have hi' : prob v i ≤ prob z i := (Finset.mem_filter.mp hi).2
    exact mul_le_mul_of_nonneg_left (by linarith [(h i).1]) (sub_nonneg.mpr hi')
  rw [← Finset.sum_mul, Finset.sum_sub_distrib] at hA
  rw [sym_center z v b]
  change (∑ i, f i) ≤ _
  rw [← split f, envelope, mul_comm (b-a)]
  exact le_trans (add_le_of_nonpos_right hB) (le_trans hA (mul_le_mul_of_nonneg_right ht hd))

theorem event_shift {z v : I → ℝ} {a b : ℝ}
    (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) (A : Finset I) :
    |(∑ i ∈ A, prob z i) - (∑ i ∈ A, prob v i)| ≤
      (exp ((b-a)/2)-1)/(exp ((b-a)/2)+1) := by
  classical
  let B := Aᶜ
  have right (x : I → ℝ) : (∑ j ∈ B, prob x j) = 1 - (∑ i ∈ A, prob x i) := by
    have hu := Finset.sum_add_sum_compl A (prob x)
    rw [prob_sum] at hu
    dsimp [B]
    linarith
  have hd : 0 ≤ b-a := by
    obtain ⟨i⟩ := (inferInstance : Nonempty I)
    linarith [(h i).1, (h i).2]
  have hp (x : I → ℝ) : (∑ i ∈ A, prob x i) ≤ 1 := by
    have hB : 0 ≤ ∑ j ∈ B, prob x j :=
      Finset.sum_nonneg (fun i _ => (prob_pos x i).le)
    rw [right] at hB
    linarith
  have hq (x : I → ℝ) : 0 ≤ ∑ i ∈ A, prob x i :=
    Finset.sum_nonneg (fun i _ => (prob_pos x i).le)
  have ho := block_odds h A B
  have rev : ∀ i, -b ≤ z i - v i ∧ z i - v i ≤ -a := by
    intro i
    constructor <;> linarith [(h i).1, (h i).2]
  have hr := block_odds rev A B
  rw [right, right] at ho
  rw [right, right, show -a - -b = b-a by ring] at hr
  exact abs_sub_le_iff.mpr ⟨mass_bound (hp z) (hq v) hd ho,
    mass_bound (hp v) (hq z) hd hr⟩

theorem binary_attains {d : ℝ} (hd : 0 ≤ d) :
    ∃ (z v : Bool → ℝ) (a b : ℝ), b-a = d ∧
      (∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) ∧
      kl z v + kl v z = envelope d := by
  refine ⟨binary (d/2), fun i => binary (d/2) (!i), -(d/2), d/2, by ring, ?_, ?_⟩
  · intro i
    cases i <;> simp [binary] <;> linarith
  · rw [binary_sym, envelope]
    ring

theorem envelope_le_quarter {d : ℝ} (hd : 0 ≤ d) : envelope d ≤ d^2/4 := by
  obtain ⟨z,v,a,b,e,h,he⟩ := binary_attains hd
  have hk := kl_quarter h
  rwa [he,e] at hk

theorem readout_envelope {z v : I → ℝ} {s r : ℝ}
    (h : ∀ i, |v i - z i - s| ≤ r) :
    kl z v + kl v z ≤ 2*r*((exp r-1)/(exp r+1)) := by
  have hb : ∀ i, s-r ≤ v i - z i ∧ v i - z i ≤ s+r := by
    intro i
    constructor <;> linarith [(abs_le.mp (h i)).1,(abs_le.mp (h i)).2]
  have hu := kl_envelope hb
  rwa [show s+r-(s-r) = 2*r by ring, envelope, show 2*r/2 = r by ring] at hu

end
end ClampStability

#print axioms ClampStability.pair_odds
#print axioms ClampStability.block_odds
#print axioms ClampStability.mass_bound
#print axioms ClampStability.kl_envelope
#print axioms ClampStability.event_shift
#print axioms ClampStability.binary_attains
#print axioms ClampStability.envelope_le_quarter
#print axioms ClampStability.readout_envelope
