import Excess
open Real Finset Filter Topology
noncomputable section
namespace Calibration
variable {V I : Type*} [Fintype I]

def path (b d : V → ℝ) (x : ℝ) (v : V) := b v + x * d v

theorem path_zero (b d : V → ℝ) : path b d 0 = b := by
  funext v
  simp [path]

theorem path_deriv (b d : V → ℝ) (x : ℝ) (v : V) :
    HasDerivAt (fun y => path b d y v) (d v) x := by
  simpa only [path, one_mul] using
    (((hasDerivAt_id' x).mul_const (d v)).const_add (b v))

theorem weighted_deriv (p b d : V → ℝ) (x : ℝ) (v : V) :
    HasDerivAt (fun y => p v * exp (path b d y v))
      ((p v * exp (path b d x v)) * d v) x := by
  rw [mul_assoc]
  exact (path_deriv b d x v).exp.const_mul (p v)

variable [Fintype V] [Nonempty V] {p : V → ℝ}

theorem mass_deriv (hp : ∀ v, 0 < p v) (b d : V → ℝ) (x : ℝ) :
    HasDerivAt (fun y => mass p (path b d y))
      (mass p (path b d x) * pair (tilt p (path b d x)) d) x := by
  have h := HasDerivAt.fun_sum (u := univ)
    (fun v _ => weighted_deriv p b d x v)
  refine h.congr_deriv ?_
  rw [pair, Finset.mul_sum]
  apply sum_congr rfl
  intro v _
  have hn := (mass_pos hp (path b d x)).ne'
  unfold tilt
  field_simp

theorem log_mass_deriv (hp : ∀ v, 0 < p v) (b d : V → ℝ) (x : ℝ) :
    HasDerivAt (fun y => log (mass p (path b d y))) (pair (tilt p (path b d x)) d) x := by
  have hn := (mass_pos hp (path b d x)).ne'
  refine ((mass_deriv hp b d x).log hn).congr_deriv ?_
  field_simp

theorem avg_deriv {f : I → ℝ → ℝ} {g : I → ℝ} {x : ℝ}
    (h : ∀ i, HasDerivAt (f i) (g i) x) :
    HasDerivAt (fun y => avg (fun i => f i y)) (avg g) x :=
  (HasDerivAt.fun_sum (u := univ) (fun i _ => h i)).div_const _

variable {P : I → V → ℝ}

theorem objective_deriv (hp : ∀ i v, 0 < P i v) (t b d : V → ℝ) (x : ℝ) :
    HasDerivAt (fun y => objective P t (path b d y))
      (pair (fitted P (path b d x) - t) d) x := by
  have hm := avg_deriv (fun i => log_mass_deriv (hp i) b d x)
  have ht := HasDerivAt.fun_sum (u := univ)
    (fun v _ => (path_deriv b d x v).const_mul (t v))
  refine (hm.sub ht).congr_deriv ?_
  rw [avg_pair (fun i => tilt (P i) (path b d x))]
  simp only [fitted, pair, Pi.sub_apply, sub_mul, sum_sub_distrib]

theorem stationary_iff (hp : ∀ i v, 0 < P i v) (t b : V → ℝ) :
    (∀ d, HasDerivAt (fun y => objective P t (path b d y)) 0 0) ↔ fitted P b = t := by
  constructor
  · intro h
    classical
    funext v
    let d : V → ℝ := fun w => if w = v then 1 else 0
    have hz := (objective_deriv hp t b d 0).unique (h d)
    simpa [path_zero, pair, d, mul_ite, sub_eq_zero] using hz
  · intro h d
    refine (objective_deriv hp t b d 0).congr_deriv ?_
    simp [path_zero, h, pair]

theorem at_minimum {f : ℝ → ℝ} {l : ℝ} (h : HasDerivAt f l 0)
    (hm : ∀ x, f 0 ≤ f x) : l = 0 := by
  have lim := h.tendsto_slope_zero
  apply le_antisymm
  · apply le_of_tendsto (lim.mono_left (nhdsLT_le_nhdsNE 0))
    refine Filter.Eventually.mono self_mem_nhdsWithin ?_
    intro x hx
    change x < 0 at hx
    rw [smul_eq_mul]
    exact mul_nonpos_of_nonpos_of_nonneg (inv_nonpos.mpr hx.le) (sub_nonneg.mpr (hm _))
  · apply ge_of_tendsto (lim.mono_left (nhdsGT_le_nhdsNE 0))
    refine Filter.Eventually.mono self_mem_nhdsWithin ?_
    intro x hx
    change 0 < x at hx
    rw [smul_eq_mul]
    exact mul_nonneg (inv_nonneg.mpr hx.le) (sub_nonneg.mpr (hm _))

theorem minimize_iff (hp : ∀ i v, 0 < P i v) (t b : V → ℝ) :
    (∀ c, objective P t b ≤ objective P t c) ↔ fitted P b = t := by
  refine ⟨?_, fun h => minimal hp h⟩
  intro hm
  apply (stationary_iff hp t b).mp
  intro d
  have hd := objective_deriv hp t b d 0
  exact hd.congr_deriv (at_minimum hd (fun x => by rw [path_zero]; exact hm _))

end Calibration
#print axioms Calibration.path_zero
#print axioms Calibration.path_deriv
#print axioms Calibration.weighted_deriv
#print axioms Calibration.mass_deriv
#print axioms Calibration.log_mass_deriv
#print axioms Calibration.avg_deriv
#print axioms Calibration.objective_deriv
#print axioms Calibration.stationary_iff
#print axioms Calibration.at_minimum
#print axioms Calibration.minimize_iff
