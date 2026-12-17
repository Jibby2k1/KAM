import Hinge
import Mathlib.Data.Real.Sqrt

/-!
The derivative of a downstream scalar objective through one softmax row.
The zero-mean representative removes the constant nullspace of the Fisher form.
All results concern strictly positive probabilities on the allowed keys.
-/
noncomputable section
namespace Fisher
open Transport Hinge Real Finset
variable {ι : Type} [Fintype ι] [Nonempty ι]

def ip (s u v : ι → ℝ) := avg (soft s) (fun i => u i * v i)
def energy (s v : ι → ℝ) := ip s v v
def dc (s v : ι → ℝ) (i : ι) := v i - avg (soft s) v
def ortho (s v : ι → ℝ) := avg (soft s) v = 0 ∧ ip s v (x s) = 0
def coeff (s u v : ι → ℝ) := ip s u v / energy s v
def rest (s u v : ι → ℝ) (i : ι) := u i - coeff s u v * v i
def proj (s u : ι → ℝ) := rest s (dc s u) (x s)
def size (s u : ι → ℝ) := √(energy s u)
def unit (s u : ι → ℝ) (i : ι) := (size s u)⁻¹ * u i
def path (s f : ι → ℝ) (t : ℝ) := (soft (along s f t)).a
def tangent (s f : ι → ℝ) (i : ι) := (soft s).a i * dc s f i

theorem ip_comm (s u v : ι → ℝ) : ip s u v = ip s v u := by
  unfold ip
  simp_rw [mul_comm (u _) (v _)]

theorem ip_const (s v : ι → ℝ) (c : ℝ) :
    ip s (fun _ => c) v = c * avg (soft s) v := avg_scale _ _ _

theorem ip_scale (s u v : ι → ℝ) (c : ℝ) :
    ip s (fun i => c * u i) v = c * ip s u v := by
  simp only [ip, mul_assoc, avg_scale]

theorem ip_sub (s u v w : ι → ℝ) :
    ip s (fun i => u i - v i) w = ip s u w - ip s v w := by
  simp only [ip, sub_mul, avg_sub]

theorem ip_dc (s u v : ι → ℝ) :
    ip s (dc s u) v = ip s u v - avg (soft s) u * avg (soft s) v := by
  unfold dc
  rw [ip_sub, ip_const]

theorem dc_mean (s v : ι → ℝ) : avg (soft s) (dc s v) = 0 := by
  unfold dc
  rw [avg_sub, avg_const, sub_self]

theorem ip_zero (s v : ι → ℝ) : ip s (fun _ => 0) v = 0 := by
  rw [ip_const, zero_mul]

theorem energy_nonneg (s v : ι → ℝ) : 0 ≤ energy s v :=
  avg_nonneg _ (fun _ => mul_self_nonneg _)

theorem energy_zero (s v : ι → ℝ) : energy s v = 0 ↔ v = (fun _ => 0) := by
  constructor
  · exact fun h => funext (weighted_square_zero s v h)
  · intro h
    rw [h, energy, ip_zero]

theorem coeff_cancel (s u v : ι → ℝ) : coeff s u v * energy s v = ip s u v := by
  by_cases h : energy s v = 0
  · rw [h, mul_zero, (energy_zero s v).mp h, ip_comm, ip_zero]
  · exact div_mul_cancel₀ _ h

theorem ip_rest (s u v w : ι → ℝ) :
    ip s (rest s u v) w = ip s u w - coeff s u v * ip s v w := by
  unfold rest
  rw [ip_sub, ip_scale]

theorem rest_perp (s u v : ι → ℝ) : ip s (rest s u v) v = 0 := by
  rw [ip_rest, ← energy, coeff_cancel, sub_self]

/-- Pythagoras, with zero captured energy on a null direction. -/
theorem pythagoras (s u v : ι → ℝ) :
    energy s u = ip s u v ^ 2 / energy s v + energy s (rest s u v) := by
  have r : energy s (rest s u v) = energy s u - coeff s u v * ip s u v := by
    unfold energy
    rw [ip_rest, ip_comm s v, rest_perp, mul_zero, sub_zero, ip_comm s u, ip_rest, ip_comm s v]
  rw [r, coeff]
  ring

theorem cauchy (s u v : ι → ℝ) :
    ip s u v ^ 2 ≤ energy s u * energy s v := by
  rcases (energy_nonneg s v).eq_or_lt with h | h
  · rw [← h, mul_zero, (energy_zero s v).mp h.symm, ip_comm, ip_zero]
    norm_num
  apply (div_le_iff₀ h).mp
  exact (le_add_of_nonneg_right (energy_nonneg s (rest s u v))).trans_eq
    (pythagoras s u v).symm

theorem proj_ortho (s u : ι → ℝ) : ortho s (proj s u) := by
  refine ⟨?_, rest_perp _ _ _⟩
  unfold proj rest
  rw [avg_sub, dc_mean, avg_scale, center, mul_zero, sub_self]

theorem proj_ip (s u v : ι → ℝ) (hv : ortho s v) : ip s (proj s u) v = ip s u v := by
  rw [proj, ip_rest, ip_dc, hv.1, ip_comm s (x s), hv.2, mul_zero, mul_zero, sub_zero, sub_zero]

theorem row_dx (s f : ι → ℝ) : HasDerivAt (path s f) (tangent s f) 0 := by
  rw [hasDerivAt_iff_tendsto_slope_zero]
  apply tendsto_pi_nhds.mpr
  intro i
  exact hasDerivAt_iff_tendsto_slope_zero.mp (p_dx s f i)

theorem neutral_entropy (s f : ι → ℝ) (hf : ortho s f) :
    HasDerivAt (fun t => entropy (soft (along s f t))) 0 0 := by
  have h := entropy_dx s f
  change HasDerivAt _ (-ip s (x s) f) 0 at h
  rw [ip_comm, hf.2, neg_zero] at h
  exact h

theorem score_dx (s f : ι → ℝ) (i : ι) :
    HasDerivAt (fun t => log (path s f t i)) (dc s f i) 0 := by
  have h := (p_dx s f i).log (score_mass (along s f 0) i).ne'
  rw [along_zero, mul_div_cancel_left₀ _ (score_mass s i).ne'] at h
  exact h

/-- A differentiable downstream objective may include all later layers and log-softmax. -/
theorem downstream (s f u : ι → ℝ) (L : (ι → ℝ) → ℝ) (D : (ι → ℝ) →L[ℝ] ℝ)
    (hd : HasFDerivAt L D (soft s).a) (hu : ∀ v, D v = ∑ i, u i * v i) :
    HasDerivAt (L ∘ path s f) (ip s u (dc s f)) 0 := by
  have h := hd.comp_hasDerivAt_of_eq 0 (row_dx s f) (by rw [path, along_zero])
  rw [hu] at h
  have e : (∑ i, u i * tangent s f i) = ip s u (dc s f) := by
    unfold ip avg tangent
    exact sum_congr rfl (fun i _ => by ring)
  rw [e] at h
  exact h

theorem neutral_iff (s f : ι → ℝ) :
    HasDerivAt (fun t => entropy (soft (along s f t))) 0 0 ↔ ortho s (dc s f) := by
  have h := entropy_dx s f
  change HasDerivAt _ (-ip s (x s) f) 0 at h
  rw [ip_comm] at h
  constructor
  · intro hd
    refine ⟨dc_mean s f, ?_⟩
    rw [ip_dc, center, mul_zero, sub_zero]
    exact neg_eq_zero.mp (h.unique hd)
  · intro hv
    have he := hv.2
    rw [ip_dc, center, mul_zero, sub_zero] at he
    rw [he, neg_zero] at h
    exact h

theorem size_sq (s u : ι → ℝ) : (size s u)^2 = energy s u :=
  sq_sqrt (energy_nonneg _ _)

theorem unit_energy (s u : ι → ℝ) (h : 0 < energy s u) :
    energy s (unit s u) = 1 := by
  have hsize : 0 < size s u := sqrt_pos_of_pos h
  unfold energy unit
  rw [ip_scale, ip_comm, ip_scale, ← energy, ← size_sq]
  field_simp

theorem ortho_scale (s u : ι → ℝ) (h : ortho s u) (c : ℝ) :
    ortho s (fun i => c * u i) := by
  constructor
  · rw [avg_scale, h.1, mul_zero]
  · rw [ip_scale, h.2, mul_zero]

theorem bound (s u f : ι → ℝ) (hf : ortho s f) (h : energy s f ≤ 1) :
    |ip s u f| ≤ size s (proj s u) := by
  rw [← proj_ip s u f hf]
  apply (Real.le_sqrt (abs_nonneg _) (energy_nonneg _ _)).mpr
  rw [sq_abs]
  exact (cauchy _ _ _).trans (mul_le_of_le_one_right (energy_nonneg _ _) h)

theorem affine_iff (s u : ι → ℝ) : energy s (proj s u) = 0 ↔
    ∃ a b : ℝ, ∀ i, u i = a * s i + b := by
  constructor
  · intro h
    refine ⟨coeff s (dc s u) (x s), avg (soft s) u -
      coeff s (dc s u) (x s) * avg (soft s) s, fun i => ?_⟩
    have hi := congrFun ((energy_zero _ _).mp h) i
    change (u i - avg (soft s) u) - coeff s (dc s u) (x s) *
      (s i - avg (soft s) s) = 0 at hi
    linarith
  · rintro ⟨a,b,h⟩
    have eq (i : ι) : u i * proj s u i =
        a * (x s i * proj s u i) + (a * avg (soft s) s + b) * proj s u i := by
      rw [h i, x]
      ring
    have hp := proj_ortho s u
    have hx : ip s (x s) (proj s u) = 0 := by rw [ip_comm, hp.2]
    rw [energy, proj_ip s u _ hp]
    unfold ip at hx ⊢
    simp only [eq, avg_add, avg_scale, hp.1, hx, mul_zero, add_zero]

/-- An optimum under a Fisher squared norm budget of one. -/
theorem optimum (s u : ι → ℝ) (h : 0 < energy s (proj s u)) :
    let f := unit s (proj s u)
    ortho s f ∧ energy s f = 1 ∧ ip s u f = size s (proj s u) := by
  have hsize : 0 < size s (proj s u) := sqrt_pos_of_pos h
  have hf : ortho s (unit s (proj s u)) := ortho_scale _ _ (proj_ortho s u) _
  refine ⟨hf, unit_energy _ _ h, ?_⟩
  dsimp only
  rw [← proj_ip s u _ hf, ip_comm]
  unfold unit
  rw [ip_scale, ← energy, ← size_sq]
  field_simp

theorem zero_gain (s u f : ι → ℝ) (hf : ortho s f) (h : energy s (proj s u) = 0) :
    ip s u f = 0 := by
  rw [← proj_ip _ _ _ hf, (energy_zero _ _).mp h, ip_zero]

theorem energy_delta (s u v : ι → ℝ) :
    energy s (fun i => u i - v i) = energy s u + energy s v - 2 * ip s u v := by
  unfold energy
  rw [ip_sub, ip_comm s u, ip_sub, ip_comm s v (fun i => u i - v i), ip_sub, ip_comm s v u]
  ring

/-- Exact directional regret includes the cost of unused budget. -/
theorem regret (s u f : ι → ℝ) (hf : ortho s f) (h : 0 < energy s (proj s u)) :
    size s (proj s u) - ip s u f =
      size s (proj s u) / 2 * (1 - energy s f +
        energy s (fun i => f i - unit s (proj s u) i)) := by
  have hsize : 0 < size s (proj s u) := sqrt_pos_of_pos h
  rw [energy_delta, unit_energy _ _ h, ip_comm s f]
  unfold unit
  rw [ip_scale, proj_ip s u f hf]
  field_simp
  ring

theorem unique (s u f : ι → ℝ) (hf : ortho s f) (h : 0 < energy s (proj s u))
    (budget : energy s f ≤ 1) (hit : ip s u f = size s (proj s u)) :
    f = unit s (proj s u) := by
  have hsize : 0 < size s (proj s u) := sqrt_pos_of_pos h
  have hz := regret s u f hf h
  rw [hit, sub_self] at hz
  have hzero := (mul_eq_zero.mp hz.symm).resolve_left (by positivity)
  have he := energy_nonneg s (fun i => f i - unit s (proj s u) i)
  have heq : energy s (fun i => f i - unit s (proj s u) i) = 0 := by linarith
  exact funext fun i => sub_eq_zero.mp (congrFun ((energy_zero _ _).mp heq) i)

/-- The Fisher energy equals the squared probability velocity weighted by 1/p. -/
theorem fisher_metric (s f : ι → ℝ) :
    ∑ i, (tangent s f i)^2 / (soft s).a i = energy s (dc s f) := by
  unfold energy ip avg tangent
  apply sum_congr rfl
  intro i _
  have hp := score_mass s i
  field_simp

theorem dc_fix (s f : ι → ℝ) (hf : ortho s f) : dc s f = f := by
  funext i
  rw [dc, hf.1, sub_zero]

theorem optimal_all (s u : ι → ℝ) :
    let f := unit s (proj s u)
    ortho s f ∧ energy s f ≤ 1 ∧ ip s u f = size s (proj s u) := by
  rcases (energy_nonneg s (proj s u)).eq_or_lt with hz|hp
  · have hf : ortho s (unit s (proj s u)) := ortho_scale _ _ (proj_ortho s u) _
    refine ⟨hf, ?_, ?_⟩ <;> dsimp only
    · have he : unit s (proj s u) = fun _ => 0 := by
        rw [(energy_zero _ _).mp hz.symm]
        funext i
        exact mul_zero _
      rw [he, energy, ip_zero]
      norm_num
    · rw [zero_gain _ _ _ hf hz.symm, size, ← hz, sqrt_zero]
  · exact ⟨(optimum s u hp).1, (optimum s u hp).2.1.le, (optimum s u hp).2.2⟩

/-- Even an uncentered edit meeting the two constraints is bounded. -/
theorem downstream_bound (s u f : ι → ℝ) (L : (ι → ℝ) → ℝ) (D : (ι → ℝ) →L[ℝ] ℝ)
    (hd : HasFDerivAt L D (soft s).a) (hu : ∀ v, D v = ∑ i, u i * v i)
    (neutral : HasDerivAt (fun t => entropy (soft (along s f t))) 0 0)
    (budget : energy s (dc s f) ≤ 1) :
    |deriv (L ∘ path s f) 0| ≤ size s (proj s u) := by
  rw [(downstream _ _ _ _ _ hd hu).deriv]
  exact bound _ _ _ ((neutral_iff _ _).mp neutral) budget

theorem downstream_sharp (s u : ι → ℝ) (L : (ι → ℝ) → ℝ) (D : (ι → ℝ) →L[ℝ] ℝ)
    (hd : HasFDerivAt L D (soft s).a) (hu : ∀ v, D v = ∑ i, u i * v i) :
    let f := unit s (proj s u)
    HasDerivAt (fun t => entropy (soft (along s f t))) 0 0 ∧
    energy s (dc s f) ≤ 1 ∧ HasDerivAt (L ∘ path s f) (size s (proj s u)) 0 := by
  obtain ⟨hf,hq,he⟩ := optimal_all s u
  refine ⟨neutral_entropy _ _ hf, ?_, ?_⟩
  · rw [dc_fix _ _ hf]
    exact hq
  · have dx := downstream s (unit s (proj s u)) u L D hd hu
    rw [dc_fix _ _ hf, he] at dx
    exact dx

theorem uniform (s u : ι → ℝ) (c : ℝ) (h : ∀ i, s i = c) :
    proj s u = dc s u ∧ ∀ f, HasDerivAt (fun t => entropy (soft (along s f t))) 0 0 := by
  have hx : x s = fun _ => 0 := by
    funext i
    rw [x, show s = fun _ => c from funext h, avg_const, sub_self]
  constructor
  · unfold proj rest
    funext i
    rw [hx, mul_zero, sub_zero]
  · intro f
    apply (neutral_iff _ _).mpr
    exact ⟨dc_mean _ _, by rw [hx, ip_comm, ip_zero]⟩

def captured (s u v : ι → ℝ) := ip s u v ^ 2 / energy s v
def fraction (s u v : ι → ℝ) := captured s u v / energy s (proj s u)

/-- A line captures the square of the signed derivative at unit Fisher length. -/
theorem captured_unit (s u v : ι → ℝ) :
    captured s u v = (ip s u (unit s v))^2 := by
  unfold captured unit
  rw [ip_comm s u (fun i => _ * _), ip_scale, ip_comm s v u, mul_pow, inv_pow, size_sq]
  ring

theorem best_on_line (s u v : ι → ℝ) (c : ℝ)
    (h : energy s (fun i => c * v i) ≤ 1) :
    ip s u (fun i => c * v i) ^ 2 ≤ captured s u v := by
  rcases (energy_nonneg s v).eq_or_lt with hz|hp
  · rw [(energy_zero _ _).mp hz.symm]
    simp only [mul_zero, captured]
    rw [ip_comm, ip_zero]
    simp
  rw [ip_comm, ip_scale, ip_comm s v u, mul_pow, captured]
  unfold energy at h
  rw [ip_scale, ip_comm, ip_scale, ← energy] at h
  apply (le_div_iff₀ hp).mpr
  calc
    _ = (c * (c * energy s v)) * ip s u v ^ 2 := by ring
    _ ≤ _ := mul_le_of_le_one_left (sq_nonneg _) h

theorem missed (s u v : ι → ℝ) (hv : ortho s v) :
    energy s (proj s u) = captured s u v + energy s (rest s (proj s u) v) := by
  have h := pythagoras s (proj s u) v
  rw [proj_ip s u _ hv] at h
  exact h

theorem cosine (s u v : ι → ℝ) (hv : ortho s v) :
    fraction s u v = ip s (proj s u) v ^ 2 /
      (energy s (proj s u) * energy s v) := by
  rw [proj_ip s u _ hv, fraction, captured]
  rw [div_div, mul_comm (energy s v)]

theorem fraction_range (s u v : ι → ℝ) (hv : ortho s v) :
    0 ≤ fraction s u v ∧ fraction s u v ≤ 1 := by
  have ht := missed s u v hv
  have hn := energy_nonneg s (rest s (proj s u) v)
  constructor
  · exact div_nonneg (div_nonneg (sq_nonneg _) (energy_nonneg _ _)) (energy_nonneg _ _)
  · rcases (energy_nonneg s (proj s u)).eq_or_lt with hz|hp
    · rw [fraction, ← hz, div_zero]
      norm_num
    · rw [fraction, div_le_iff₀ hp]
      linarith

theorem hinge_ortho (s : ι → ℝ) : ortho s (centered s) :=
  ⟨centered_mean s, centered_orthogonal s⟩

theorem hinge_miss (s u : ι → ℝ) :
    energy s (proj s u) = ip s u (centered s)^2 / info s +
      energy s (rest s (proj s u) (centered s)) := missed _ _ _ (hinge_ortho s)

theorem hinge_projected (s : ι → ℝ) :
    proj s (fun i => hinge (x s i)) = centered s := by
  have hc : coeff s (dc s (fun i => hinge (x s i))) (x s) = beta s := by
    rw [coeff, ip_dc, center, mul_zero, sub_zero, ip_comm]
    rfl
  have hg : avg (soft s) (g s) = avg (soft s) (fun i => hinge (x s i)) := by
    unfold g
    rw [avg_sub, avg_scale, center, mul_zero, sub_zero]
  funext i
  rw [proj, rest, hc, dc, centered, hg, g]
  ring

theorem ortho_rest (s v w : ι → ℝ) (hv : ortho s v) (hw : ortho s w) :
    ortho s (rest s v w) := by
  constructor
  · unfold rest
    rw [avg_sub, hv.1, avg_scale, hw.1, mul_zero, sub_self]
  · rw [ip_rest, hv.2, hw.2, mul_zero, sub_self]

theorem hinge_lossless (s u : ι → ℝ) :
    energy s (proj s u) = captured s u (centered s) ↔
      ∃ a b c : ℝ, ∀ i, u i = a * s i + b + c * hinge (x s i) := by
  let w := rest s (proj s u) (centered s)
  have hsplit : energy s (proj s u) = captured s u (centered s) + energy s w :=
    missed _ _ _ (hinge_ortho s)
  constructor
  · intro heq
    have he : energy s w = 0 := by linarith
    have hw := (energy_zero _ _).mp he
    let c := coeff s (proj s u) (centered s)
    let a := coeff s (dc s u) (x s) - c * beta s
    refine ⟨a, avg (soft s) u - a * avg (soft s) s - c * avg (soft s) (g s), c, ?_⟩
    intro i
    have h := congrFun hw i
    change (u i - avg (soft s) u - coeff s (dc s u) (x s) * x s i) -
      c * (hinge (x s i) - beta s * x s i - avg (soft s) (g s)) = 0 at h
    unfold a
    simp only [x] at h ⊢
    linarith
  · rintro ⟨a,b,c,fit⟩
    have hw : ortho s w := ortho_rest s _ _ (proj_ortho s u) (hinge_ortho s)
    have hz : ip s (centered s) w = 0 := by rw [ip_comm]; exact rest_perp _ _ _
    have hh : ip s (fun i => hinge (x s i)) w = 0 := by
      rw [← proj_ip _ _ _ hw, hinge_projected, hz]
    have hx : ip s (x s) w = 0 := by rw [ip_comm, hw.2]
    have hu : ip s u w = 0 := by
      have h (i : ι) : u i * w i =
          a * (x s i * w i) + (a * avg (soft s) s + b) * w i + c * (hinge (x s i) * w i) := by
        rw [fit i, x]
        ring
      unfold ip at hh hx ⊢
      simp only [h, avg_add, avg_scale, hw.1, hh, hx, mul_zero, add_zero]
    have hq : energy s w = 0 := by
      change ip s (rest s (proj s u) (centered s)) w = 0
      rw [ip_rest, hz, proj_ip _ _ _ hw, hu, mul_zero, sub_self]
    rw [hsplit, hq, add_zero]

/-- Utility differences within a tied score force a strictly positive hinge deficit. -/
theorem tie_obstruction (s u : ι → ℝ) (i j : ι) (tie : s i = s j) (different : u i ≠ u j) :
    captured s u (centered s) < energy s (proj s u) := by
  have hl := missed s u _ (hinge_ortho s)
  have he := energy_nonneg s (rest s (proj s u) (centered s))
  refine lt_of_le_of_ne (by linarith) ?_
  intro eq
  obtain ⟨a,b,c,fit⟩ := (hinge_lossless s u).mp eq.symm
  apply different
  rw [fit i, fit j, x, x, tie]

/-- A full first-order signal may be invisible to every transformation of the score alone. -/
theorem tie_contrast (s : ι → ℝ) (i j : ι) (hne : i ≠ j) (tie : s i = s j) :
    ∃ u : ι → ℝ, 0 < energy s (proj s u) ∧ ∀ f : ι → ℝ, f i = f j → ip s u f = 0 := by
  classical
  let u : ι → ℝ := fun k => (if k = i then 1 else 0) - (if k = j then 1 else 0)
  refine ⟨u, ?_, ?_⟩
  · refine lt_of_le_of_ne (energy_nonneg _ _) ?_
    intro he
    obtain ⟨a,b,fit⟩ := (affine_iff _ _).mp he.symm
    have h : u i = u j := by rw [fit i, fit j, tie]
    simp [u, hne, hne.symm] at h
    norm_num at h
  · intro f hf
    have hp : (soft s).a i = (soft s).a j := by
      change exp (s i) / z s = exp (s j) / z s
      rw [tie]
    simp [ip, avg, u, sub_mul, mul_sub, ite_mul, mul_ite, sum_sub_distrib, hp, hf]

/-- Separates the price of the entropy constraint from the price of the hinge. -/
theorem three_way (s u : ι → ℝ) :
    energy s (dc s u) = captured s (dc s u) (x s) + captured s u (centered s) +
      energy s (rest s (proj s u) (centered s)) := by
  have h : energy s (dc s u) = captured s (dc s u) (x s) + energy s (proj s u) :=
    pythagoras s (dc s u) (x s)
  rw [h, missed s u _ (hinge_ortho s), add_assoc]

/-- A utility specified by three score levels spanning the kink is always interpolable. -/
theorem three_scores (s u : ι → ℝ) (i j k : ι)
    (hi : x s i < 0) (hk : 0 < x s k) (hij : x s i < x s j) (hjk : x s j < x s k)
    (cover : ∀ n, (s n = s i ∧ u n = u i) ∨ (s n = s j ∧ u n = u j) ∨
      (s n = s k ∧ u n = u k)) :
    energy s (proj s u) = captured s u (centered s) := by
  apply (hinge_lossless s u).mpr
  suffices ∃ a b c : ℝ, u i = a * x s i + b + c * hinge (x s i) ∧
    u j = a * x s j + b + c * hinge (x s j) ∧
    u k = a * x s k + b + c * hinge (x s k) by
    obtain ⟨a,b,c,yi,yj,yk⟩ := this
    refine ⟨a,b-a * avg (soft s) s,c,fun n => ?_⟩
    rcases cover n with ⟨hs,hu⟩|⟨hs,hu⟩|⟨hs,hu⟩
    · rw [hu, yi, x, x, hs]; ring
    · rw [hu, yj, x, x, hs]; ring
    · rw [hu, yk, x, x, hs]; ring
  rw [hinge, max_eq_right hi.le, hinge, hinge, max_eq_left hk.le]
  rcases le_total (x s j) 0 with hj|hj
  · let a := (u j - u i)/(x s j - x s i)
    let b := u i - a * x s i
    let c := (u k - a * x s k - b)/x s k
    have hm : a * (x s j - x s i) = u j - u i := div_mul_cancel₀ _ (sub_ne_zero.mpr hij.ne')
    have hc : c * x s k = u k - a * x s k - b := div_mul_cancel₀ _ hk.ne'
    refine ⟨a,b,c,?_,?_,?_⟩
    · unfold b; ring
    · rw [max_eq_right hj, mul_zero]
      unfold b; linarith
    · rw [hc]; ring
  · let m := (u k - u j)/(x s k - x s j)
    let b := u j - m * x s j
    let a := (u i - b)/x s i
    have hm : m * (x s k - x s j) = u k - u j := div_mul_cancel₀ _ (sub_ne_zero.mpr hjk.ne')
    have ha : a * x s i = u i - b := div_mul_cancel₀ _ hi.ne
    refine ⟨a,b,m-a,?_,?_,?_⟩
    · rw [ha]; ring
    · rw [max_eq_left hj]
      unfold b; ring
    · unfold b; linarith

/-- Convert a gradient with respect to pre-softmax logits into the weighted form. -/
theorem logit_form (s u f : ι → ℝ) :
    ip s u (dc s f) = ∑ i, ((soft s).a i * dc s u i) * f i := by
  have hs : ip s u (dc s f) = ip s (dc s u) f := by
    rw [ip_comm, ip_dc, ip_dc, ip_comm s f, mul_comm (avg (soft s) f)]
  rw [hs]
  unfold ip avg
  simp only [mul_assoc]

theorem logit_norm (s u : ι → ℝ) :
    energy s (dc s u) = ∑ i, ((soft s).a i * dc s u i)^2 / (soft s).a i :=
  (fisher_metric s u).symm

theorem proj_fixed (s u : ι → ℝ) (hu : ortho s u) : proj s u = u := by
  unfold proj rest coeff
  rw [dc_fix _ _ hu, hu.2, zero_div]
  funext i
  simp

def fourScore (i : Fin 4) : ℝ := i.val * log 2
def fourUtility (i : Fin 4) : ℝ :=
  if i.val = 0 then 1 else if i.val = 1 then -1 else if i.val = 2 then 1/4 else 0

theorem four_avg (v : Fin 4 → ℝ) :
    avg (soft fourScore) v = (v 0 + 2 * v 1 + 4 * v 2 + 8 * v 3) / 15 := by
  have he (i : Fin 4) : exp (fourScore i) = (2:ℝ)^i.val := by
    rw [fourScore, exp_nat_mul, exp_log (by norm_num : (0:ℝ) < 2)]
  unfold avg
  change ∑ i, exp (fourScore i) / (∑ j, exp (fourScore j)) * v i = _
  simp only [he, Fin.sum_univ_four]
  norm_num
  ring

/-- Exact four-key obstruction with distinct logits and a live but uninformative hinge. -/
theorem four_miss :
    energy fourScore (proj fourScore fourUtility) = 13 / 60 ∧
    captured fourScore fourUtility (centered fourScore) = 0 ∧
    0 < info fourScore := by
  have hp : 0 < log 2 := log_pos (by norm_num)
  have hm : avg (soft fourScore) fourScore = (34/15) * log 2 := by
    rw [four_avg]
    norm_num [fourScore]
    ring
  have hx (i : Fin 4) : x fourScore i = (i.val - 34/15 : ℝ) * log 2 := by
    rw [x, hm, fourScore]
    ring
  have y0 : fourUtility 0 = 1 := by rfl
  have y1 : fourUtility 1 = -1 := by rfl
  have y2 : fourUtility 2 = 1/4 := by rfl
  have y3 : fourUtility 3 = 0 := by rfl
  have hu : ortho fourScore fourUtility := by
    constructor
    · norm_num [four_avg, y0, y1, y2, y3]
    · norm_num [ip, four_avg, y0, y1, y2, y3, hx]
      ring
  have hi : x fourScore 0 < 0 := by rw [hx]; norm_num; linarith
  have hj : x fourScore 1 < 0 := by rw [hx]; norm_num; linarith
  have hk : x fourScore 2 < 0 := by rw [hx]; norm_num; linarith
  have hl : 0 < x fourScore 3 := by rw [hx]; norm_num; linarith
  refine ⟨?_, ?_, ?_⟩
  · rw [proj_fixed _ _ hu]
    norm_num [energy, ip, four_avg, y0, y1, y2, y3]
  · have e : ip fourScore fourUtility (centered fourScore) = 0 := by
      rw [ip_comm, ← hinge_projected, proj_ip _ _ _ hu]
      norm_num [ip, four_avg, y0, y1, y2, y3, hinge, max_eq_right hi.le,
        max_eq_right hj.le, max_eq_right hk.le]
    rw [captured, e]
    simp
  · apply info_pos
    apply three_levels fourScore 0 1 3 hi hl
    · rw [hx, hx]; norm_num; linarith
    · linarith

end Fisher
#print axioms Fisher.ip_comm
#print axioms Fisher.ip_const
#print axioms Fisher.ip_scale
#print axioms Fisher.ip_sub
#print axioms Fisher.ip_dc
#print axioms Fisher.dc_mean
#print axioms Fisher.ip_zero
#print axioms Fisher.energy_nonneg
#print axioms Fisher.energy_zero
#print axioms Fisher.coeff_cancel
#print axioms Fisher.ip_rest
#print axioms Fisher.rest_perp
#print axioms Fisher.pythagoras
#print axioms Fisher.cauchy
#print axioms Fisher.proj_ortho
#print axioms Fisher.proj_ip
#print axioms Fisher.row_dx
#print axioms Fisher.neutral_entropy
#print axioms Fisher.score_dx
#print axioms Fisher.downstream
#print axioms Fisher.neutral_iff
#print axioms Fisher.size_sq
#print axioms Fisher.unit_energy
#print axioms Fisher.ortho_scale
#print axioms Fisher.bound
#print axioms Fisher.affine_iff
#print axioms Fisher.optimum
#print axioms Fisher.zero_gain
#print axioms Fisher.energy_delta
#print axioms Fisher.regret
#print axioms Fisher.unique
#print axioms Fisher.fisher_metric
#print axioms Fisher.dc_fix
#print axioms Fisher.optimal_all
#print axioms Fisher.downstream_bound
#print axioms Fisher.downstream_sharp
#print axioms Fisher.uniform
#print axioms Fisher.captured_unit
#print axioms Fisher.best_on_line
#print axioms Fisher.missed
#print axioms Fisher.cosine
#print axioms Fisher.fraction_range
#print axioms Fisher.hinge_ortho
#print axioms Fisher.hinge_miss
#print axioms Fisher.hinge_projected
#print axioms Fisher.ortho_rest
#print axioms Fisher.hinge_lossless
#print axioms Fisher.tie_obstruction
#print axioms Fisher.tie_contrast
#print axioms Fisher.three_way
#print axioms Fisher.three_scores
#print axioms Fisher.logit_form
#print axioms Fisher.logit_norm
#print axioms Fisher.proj_fixed
#print axioms Fisher.four_avg
#print axioms Fisher.four_miss
