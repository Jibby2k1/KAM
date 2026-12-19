import LogScore

open Equiv
noncomputable section
namespace Routing

/-- Relative change in probability assigned to the recorded outcome. -/
def motion (r : Row) (c a : Weight) := (a.val - c.val) * slope r c
def penalty (x : ℝ) := x - Real.log (1+x)

theorem relative (r : Row) (c a : Weight) :
    1 + motion r c a = mix r a / mix r c := by
  have h := mix_pos r c
  unfold motion slope
  field_simp
  unfold mix
  ring

theorem possible (r : Row) (c a : Weight) : 0 < 1 + motion r c a := by
  rw [relative]
  exact div_pos (mix_pos r a) (mix_pos r c)

theorem penalty_bounds (x : ℝ) (h : 0 < 1+x) :
    0 ≤ penalty x ∧ penalty x ≤ x^2 / (1+x) := by
  have hl := (log_bounds h zero_lt_one).1
  have hu := Real.log_le_sub_one_of_pos h
  rw [Real.log_one, sub_zero, add_sub_cancel_left] at hl
  have he : x - x/(1+x) = x^2/(1+x) := by field_simp; ring
  unfold penalty
  rw [← he]
  constructor <;> linarith

theorem penalty_strict (x : ℝ) (h : 0 < 1+x) (hx : x ≠ 0) :
    0 < penalty x := by
  have hn : 1+x ≠ 1 := by exact fun he => hx (by linarith)
  unfold penalty
  linarith [Real.log_lt_sub_one_of_pos h hn]

theorem exact_row (r : Row) (c a : Weight) :
    score r a - score r c = motion r c a - penalty (motion r c a) := by
  unfold score penalty
  rw [sub_sub_cancel, relative, Real.log_div (mix_pos r a).ne' (mix_pos r c).ne']

def step (c a u : Weight) : Weight :=
  ⟨c.val + u.val * (a.val - c.val), by
    constructor
    · linarith [mul_nonneg (sub_nonneg.mpr u.property.2) c.property.1,
                mul_nonneg u.property.1 a.property.1]
    · linarith [mul_nonneg (sub_nonneg.mpr u.property.2) (sub_nonneg.mpr c.property.2),
                mul_nonneg u.property.1 (sub_nonneg.mpr a.property.2)]⟩

theorem step_motion (r : Row) (c a u : Weight) :
    motion r c (step c a u) = motion r c a * u.val := by
  simp only [motion, step]
  ring

theorem damped_penalty (r : Row) (c a u : Weight) (hu : u.val ≤ 1/2) :
    penalty (motion r c (step c a u)) ≤ (motion r c a)^2 * (2 * u.val^2) := by
  have hp := possible r c (step c a u)
  refine (penalty_bounds _ hp).2.trans ?_
  apply (div_le_iff₀ hp).mpr
  rw [step_motion]
  have hhalf : 1/2 ≤ 1 + motion r c a * u.val := by
    linarith [mul_nonneg (possible r c a).le u.property.1]
  have hsq : 0 ≤ (motion r c a)^2 * (2 * u.val^2) := by positivity
  linarith [mul_le_mul_of_nonneg_left hhalf hsq]

variable {I : Type*} [Fintype I]

def fixed (r : I → Row) (c : Weight) := avg fun i => score (r i) c
def benefit (r : I → Row) (c : Weight) (a : I → Weight) :=
  avg fun i => motion (r i) c (a i)
def cost (r : I → Row) (c : Weight) (a : I → Weight) :=
  avg fun i => penalty (motion (r i) c (a i))
def energy (r : I → Row) (c : Weight) (a : I → Weight) :=
  avg fun i => (motion (r i) c (a i))^2

theorem exact_gain (r : I → Row) (c : Weight) (a : I → Weight) :
    assigned r a - fixed r c = benefit r c a - cost r c a := by
  rw [assigned, fixed, ← avg_sub]
  simp_rw [exact_row]
  exact avg_sub _ _

theorem cost_nonneg (r : I → Row) (c : Weight) (a : I → Weight) :
    0 ≤ cost r c a :=
  avg_nonneg (fun i => (penalty_bounds _ (possible (r i) c (a i))).1)

theorem gain_upper (r : I → Row) (c : Weight) (a : I → Weight) :
    assigned r a - fixed r c ≤ benefit r c a := by
  rw [exact_gain]
  exact sub_le_self _ (cost_nonneg _ _ _)

theorem slope_scale (r : I → Row) (c : Weight) (a : I → Weight) (u : Weight) :
    benefit r c (fun i => step c (a i) u) = benefit r c a * u.val := by
  unfold benefit
  simp_rw [step_motion]
  exact avg_mul _ _

theorem guaranteed (r : I → Row) (c : Weight) (a : I → Weight) (u : Weight)
    (hu : u.val ≤ 1/2) :
    benefit r c a * u.val - energy r c a * (2*u.val^2) ≤
      assigned r (fun i => step c (a i) u) - fixed r c := by
  rw [exact_gain, slope_scale, energy, ← avg_mul]
  exact sub_le_sub_left (avg_le fun i => damped_penalty (r i) c (a i) u hu) _

/-- A positive step along this single ray exists exactly for positive mean motion.
    This is a finite-sample existence result, not a rule for choosing a test step. -/
theorem viable (r : I → Row) (c : Weight) (a : I → Weight) :
    (∃ u : Weight, 0 < u.val ∧ fixed r c < assigned r (fun i => step c (a i) u)) ↔
      0 < benefit r c a := by
  constructor
  · rintro ⟨u,hu,h⟩
    have hm := lt_of_lt_of_le (sub_pos.mpr h) (gain_upper _ _ _)
    rw [slope_scale] at hm
    exact (mul_pos_iff_of_pos_right hu).mp hm
  · intro h
    have he : 0 ≤ energy r c a := avg_nonneg fun _ => sq_nonneg _
    let d := 2 * (benefit r c a + energy r c a)
    have hd : 0 < d := by unfold d; positivity
    have hu : 0 < benefit r c a / d := div_pos h hd
    have hhalf : benefit r c a / d ≤ 1/2 := by
      rw [div_le_iff₀ hd]
      unfold d
      linarith
    let u : Weight := ⟨benefit r c a / d, hu.le, by linarith⟩
    have hz : benefit r c a - 2*energy r c a*u.val > 0 := by
      change 0 < benefit r c a - 2*energy r c a*(benefit r c a/d)
      rw [sub_pos, ← mul_div_assoc, div_lt_iff₀ hd]
      unfold d
      linarith only [sq_pos_of_pos h]
    refine ⟨u, hu, sub_pos.mp (lt_of_lt_of_le ?_ (guaranteed r c a u hhalf))⟩
    have hp : 0 < u.val := hu
    linarith only [mul_pos hz hp]

end Routing

#print axioms Routing.relative
#print axioms Routing.possible
#print axioms Routing.penalty_bounds
#print axioms Routing.penalty_strict
#print axioms Routing.exact_row
#print axioms Routing.step_motion
#print axioms Routing.damped_penalty
#print axioms Routing.exact_gain
#print axioms Routing.cost_nonneg
#print axioms Routing.gain_upper
#print axioms Routing.slope_scale
#print axioms Routing.guaranteed
#print axioms Routing.viable
