import Motion
open Real Finset
noncomputable section
namespace Calibration
variable {V I : Type*} [Fintype V] [Fintype I]

theorem avg_le {x y : I → ℝ} (h : ∀ i, x i ≤ y i) : avg x ≤ avg y :=
  div_le_div_of_nonneg_right (sum_le_sum (fun i _ => h i)) (Nat.cast_nonneg _)

theorem avg_const [Nonempty I] (k : ℝ) : avg (fun _ : I => k) = k := by
  have hn := (card_pos I).ne'
  simp only [avg, sum_const, card_univ, nsmul_eq_mul]
  field_simp

variable [Nonempty V] {P : I → V → ℝ}

theorem objective_continuous (hp : ∀ i v, 0 < P i v) (t : V → ℝ) :
    Continuous (objective P t) := by
  have hm (i : I) : Continuous (fun b => log (mass (P i) b)) := by
    apply Continuous.log _ (fun b => (mass_pos (hp i) b).ne')
    exact continuous_finset_sum univ (fun v _ =>
      continuous_const.mul (Real.continuous_exp.comp (continuous_apply v)))
  exact ((continuous_finset_sum univ (fun i _ => hm i)).div_const _).sub
    (continuous_finset_sum univ (fun v _ => continuous_const.mul (continuous_apply v)))

variable [Nonempty I] {t : V → ℝ}

theorem remove_constant (hp : ∀ i v, 0 < P i v) (ht : ∑ v, t v = 1)
    (b : V → ℝ) (k : ℝ) :
    objective P t (fun v => b v - k) = objective P t b := by
  have he (i : I) : log (mass (P i) (fun v => b v - k)) = log (mass (P i) b) - k := by
    have h : mass (P i) (fun v => b v - k) = mass (P i) b / exp k := by
      simp only [mass, exp_sub, ← mul_div_assoc, sum_scaled]
    rw [h, log_div (mass_pos (hp i) b).ne' (exp_pos k).ne', log_exp]
  simp only [objective, pair, he, avg_sub, avg_const, mul_sub, sum_sub_distrib,
    ← Finset.sum_mul, ht]
  ring

omit [Nonempty V] [Nonempty I] in
/-- For centered candidates in the zero-bias sublevel set, even a rare token has a
finite lower bound on its bias whenever its target weight is positive. -/
theorem coordinate_bound (hp : ∀ i v, 0 < P i v) (ht : ∀ v, 0 < t v)
    (u : V → ℝ) (hu : ∀ v, u v ≤ 0) (m : V) (hm : u m = 0)
    (hs : objective P t u ≤ objective P t 0) (v : V) :
    (avg (fun i => log (P i m)) - objective P t 0) / t v ≤ u v := by
  have hrow : avg (fun i => log (P i m)) ≤ avg (fun i => log (mass (P i) u)) := by
    apply avg_le
    intro i
    apply log_le_log (hp i m)
    have hx := single_le_sum (s := univ) (f := fun w => P i w * exp (u w))
      (fun w _ => (mul_pos (hp i w) (exp_pos _)).le) (mem_univ m)
    simpa only [hm, exp_zero, mul_one, mass] using hx
  have hv : pair t u ≤ t v * u v := by
    have hx := single_le_sum (s := univ) (f := fun w => -(t w * u w))
      (fun w _ => neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (ht w).le (hu w)))
      (mem_univ v)
    rw [sum_neg_distrib, neg_le_neg_iff] at hx
    exact hx
  rw [div_le_iff₀ (ht v), mul_comm (u v)]
  change avg (fun i => log (mass (P i) u)) - pair t u ≤ _ at hs
  linarith

theorem attained (hp : ∀ i v, 0 < P i v) (ht : ∀ v, 0 < t v) (hs : ∑ v, t v = 1) :
    ∃ b, ∀ c, objective P t b ≤ objective P t c := by
  obtain ⟨a, _, ha⟩ :=
    exists_min_image univ (fun v => avg (fun i => log (P i v))) univ_nonempty
  let low := fun v => min 0 ((avg (fun i => log (P i a)) - objective P t 0) / t v)
  have h0 : (0 : V → ℝ) ∈ Set.Icc low 0 := ⟨fun _ => min_le_left _ _, le_rfl⟩
  obtain ⟨b, _, hb⟩ := isCompact_Icc.exists_isMinOn ⟨0, h0⟩
    (objective_continuous hp t).continuousOn
  refine ⟨b, fun c => ?_⟩
  rcases le_total (objective P t 0) (objective P t c) with hc | hc
  · exact (hb h0).trans hc
  obtain ⟨m, _, hm⟩ := exists_max_image univ c univ_nonempty
  let u := fun v => c v - c m
  have hu : ∀ v, u v ≤ 0 := fun v => sub_nonpos.mpr (hm v (mem_univ _))
  have he : objective P t u = objective P t c := remove_constant hp hs c (c m)
  rw [← he]
  apply hb
  refine ⟨fun v => le_trans (min_le_right _ _) ?_, fun v => hu v⟩
  refine le_trans ?_ (coordinate_bound hp ht u hu m (sub_self _)
    (he.le.trans hc) v)
  exact div_le_div_of_nonneg_right
    (sub_le_sub (ha m (mem_univ _)) le_rfl) (ht v).le

theorem smooth_match (hp : ∀ i v, 0 < P i v) (hn : ∀ i, ∑ v, P i v = 1)
    {e : V → ℝ} (he : ∀ v, 0 ≤ e v) (hs : ∑ v, e v = 1)
    {ρ : ℝ} (h0 : 0 < ρ) (h1 : ρ ≤ 1) :
    ∃ b, fitted P b = smooth P e ρ := by
  obtain ⟨b, hb⟩ := attained hp (smooth_pos hp he h0 h1) (smooth_sum hn hs ρ)
  exact ⟨b, (minimize_iff hp _ b).mp hb⟩

theorem fit_positive (hp : ∀ i v, 0 < P i v) (b : V → ℝ) (v : V) :
    0 < fitted P b v :=
  div_pos (sum_pos (fun i _ => tilt_pos (hp i) b v) univ_nonempty) (card_pos I)

theorem match_iff (hp : ∀ i v, 0 < P i v) :
    (∃ b, fitted P b = t) ↔ (∀ v, 0 < t v) ∧ ∑ v, t v = 1 := by
  constructor
  · rintro ⟨b, rfl⟩
    exact ⟨fit_positive hp b, marginal_sum (fun i => tilt_sum (hp i) b)⟩
  · rintro ⟨ht, hs⟩
    obtain ⟨b, hb⟩ := attained hp ht hs
    exact ⟨b, (minimize_iff hp _ b).mp hb⟩

end Calibration
#print axioms Calibration.avg_le
#print axioms Calibration.avg_const
#print axioms Calibration.objective_continuous
#print axioms Calibration.remove_constant
#print axioms Calibration.coordinate_bound
#print axioms Calibration.attained
#print axioms Calibration.smooth_match
#print axioms Calibration.fit_positive
#print axioms Calibration.match_iff
