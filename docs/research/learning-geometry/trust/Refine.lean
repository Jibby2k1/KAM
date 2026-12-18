import Potential

open Finset Potential
noncomputable section
namespace Refine

/-- Positive movement or a motionless cell. The latter has zero alignment. -/
def valid (A B : ℝ) : Prop := 0 ≤ B ∧ (B = 0 → A = 0)

variable {I K C : Type*}
variable {A B a U V : ℝ}

theorem valid_brier (T : Finset I) (S : Finset K) (Y P Q : I → K → ℝ) :
    valid (align T S Y P Q) (energy T S P Q) := by
  refine ⟨energy_nonneg T S P Q, ?_⟩
  intro hz
  have h := zero_energy T S Y P Q hz 1
  rw [pooled, hz] at h
  unfold quad at h
  linarith

/-- For the clipped optimum, no feasible movement has positive first derivative. -/
theorem normal (h : valid A B) (ha : a ∈ Set.Icc (0:ℝ) 1) :
    (a - clip A B) * (A - clip A B * B) ≤ 0 := by
  rcases h.1.eq_or_lt with hz | hb
  · simp [h.2 hz.symm, hz.symm]
  by_cases hl : A ≤ 0
  · rw [zero_end hb hl, sub_zero, zero_mul, sub_zero]
    exact mul_nonpos_of_nonneg_of_nonpos ha.1 hl
  by_cases hu : B ≤ A
  · rw [one_end hb hu, one_mul]
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr ha.2) (sub_nonneg.mpr hu)
  rw [interior hb (le_of_not_ge hl) (le_of_not_ge hu), div_mul_cancel₀ _ hb.ne',
    sub_self, mul_zero]

theorem gap (A B a t : ℝ) :
    quad A B t - quad A B a = B * (t-a)^2 - 2 * ((a-t)*(A-t*B)) := by
  unfold quad
  ring

theorem clipped (h : valid A B) (ha : a ∈ Set.Icc (0:ℝ) 1) :
    B * (clip A B - a)^2 ≤ quad A B (clip A B) - quad A B a := by
  rw [gap]
  linarith only [normal h ha]

/-- Exact even at the endpoints when the unconstrained optimum just touches a bound. -/
theorem exact_gap (hl : 0 ≤ A) (hu : A ≤ B) (a : ℝ) :
    quad A B (clip A B) - quad A B a = B * (clip A B - a)^2 := by
  rcases (hl.trans hu).eq_or_lt with hz | hb
  · have ha : A = 0 := le_antisymm (hu.trans hz.ge) hl
    simp [ha, hz.symm, quad]
  rw [gap, interior hb hl hu, div_mul_cancel₀ _ hb.ne', sub_self, mul_zero, mul_zero, sub_zero]

theorem zero_gap (a : ℝ) : quad 0 0 (clip 0 0) - quad 0 0 a = 0 := by
  simp [quad]

/-- Price of fitting the gate from estimated moments U,V. The zero case has no movement. -/
def price (A B U V : ℝ) :=
  if B = 0 then 0 else ((A-U) - clip U V * (B-V))^2 / B

theorem fitting (h : valid A B) (hu : valid U V) :
    quad A B (clip A B) - quad A B (clip U V) ≤ price A B U V := by
  rcases h.1.eq_or_lt with hz | hb
  · simp [h.2 hz.symm, hz.symm, price, quad]
  let t := clip A B
  let d := clip U V
  let e := (A-U) - d*(B-V)
  have hn : (t-d)*(U-d*V) ≤ 0 := normal hu (feasible A B)
  unfold price
  rw [if_neg hb.ne']
  change quad A B t - quad A B d ≤ e^2 / B
  calc
    _ = 2*((t-d)*(U-d*V)) + (2*(t-d)*e - B*(t-d)^2) := by
      unfold quad e
      ring
    _ ≤ 2*(t-d)*e - B*(t-d)^2 := add_le_of_nonpos_left
      (mul_nonpos_of_nonneg_of_nonpos (by norm_num) hn)
    _ ≤ _ := by
      apply (le_div_iff₀ hb).mpr
      linarith only [sq_nonneg (e-B*(t-d))]

theorem net_bound (h : valid A B) (hu : valid U V) (ha : a ∈ Set.Icc (0:ℝ) 1) :
    B * (clip A B - a)^2 - price A B U V ≤ quad A B (clip U V) - quad A B a := by
  linarith only [fitting h hu, clipped h ha]

section Contexts

variable [Fintype C]
variable {l b u v : C → ℝ}

def total (l b w : C → ℝ) := ∑ c, quad (l c) (b c) (w c)
def oracle (l b : C → ℝ) := fun c => clip (l c) (b c)
def spread (l b : C → ℝ) (a : ℝ) := ∑ c, b c * (oracle l b c - a)^2
def budget (l b u v : C → ℝ) := ∑ c, price (l c) (b c) (u c) (v c)

theorem spread_nonneg (h : ∀ c, valid (l c) (b c)) (a : ℝ) : 0 ≤ spread l b a :=
  sum_nonneg fun c _ => mul_nonneg (h c).1 (sq_nonneg _)

theorem refine_bound (h : ∀ c, valid (l c) (b c)) (ha : a ∈ Set.Icc (0:ℝ) 1) :
    spread l b a ≤ total l b (oracle l b) - total l b (fun _ => a) := by
  unfold total
  rw [← sum_sub_distrib]
  exact sum_le_sum fun c _ => clipped (h c) ha

theorem refine_exact (h : ∀ c, 0 ≤ l c ∧ l c ≤ b c) (a : ℝ) :
    total l b (oracle l b) - total l b (fun _ => a) = spread l b a := by
  unfold total
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun c _ => exact_gap (h c).1 (h c).2 a

theorem refine_strict (h : ∀ c, valid (l c) (b c)) (ha : a ∈ Set.Icc (0:ℝ) 1)
    (hd : ∃ c, 0 < b c ∧ oracle l b c ≠ a) :
    total l b (fun _ => a) < total l b (oracle l b) := by
  obtain ⟨c,hb,hc⟩ := hd
  apply sub_pos.mp
  apply lt_of_lt_of_le _ (refine_bound h ha)
  exact sum_pos' (fun d _ => mul_nonneg (h d).1 (sq_nonneg _))
    ⟨c, mem_univ _, mul_pos hb (sq_pos_of_ne_zero (sub_ne_zero.mpr hc))⟩

theorem fitted_bound (h : ∀ c, valid (l c) (b c)) (hu : ∀ c, valid (u c) (v c))
    (ha : a ∈ Set.Icc (0:ℝ) 1) :
    spread l b a - budget l b u v ≤ total l b (oracle u v) - total l b (fun _ => a) := by
  unfold total spread budget
  rw [← sum_sub_distrib, ← sum_sub_distrib]
  exact sum_le_sum fun c _ => net_bound (h c) (hu c) ha

theorem fitted_strict (h : ∀ c, valid (l c) (b c)) (hu : ∀ c, valid (u c) (v c))
    (ha : a ∈ Set.Icc (0:ℝ) 1) (hp : budget l b u v < spread l b a) :
    total l b (fun _ => a) < total l b (oracle u v) :=
  sub_pos.mp (lt_of_lt_of_le (sub_pos.mpr hp) (fitted_bound h hu ha))

end Contexts

section Rows

variable [Fintype C] [DecidableEq C]
variable (T : Finset I) (S : Finset K) (g : I → C) (Y P Q : I → K → ℝ)

/-- A partition specified by a single label g for each row. Empty cells are allowed. -/
def cellA (c : C) := align (T.filter fun i => g i = c) S Y P Q
def cellB (c : C) := energy (T.filter fun i => g i = c) S P Q
def risk (w : C → ℝ) :=
  ∑ i ∈ T, brier S (Y i) (blend (P i) (Q i) (w (g i)))

omit [Fintype C] in
theorem cell_valid (c : C) :
    valid (cellA T S g Y P Q c) (cellB T S g P Q c) :=
  valid_brier _ S Y P Q

theorem total_eq (w : C → ℝ) :
    total (cellA T S g Y P Q) (cellB T S g P Q) w =
    (∑ i ∈ T, brier S (Y i) (P i)) - risk T S g Y P Q w := by
  calc
    _ = ∑ c, ∑ i ∈ T with g i = c, gain S (Y i) (P i) (Q i) (w (g i)) := by
      refine sum_congr rfl fun c _ => ?_
      unfold cellA cellB
      rw [← pooled]
      exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]
    _ = _ := by
      rw [sum_fiberwise T g (fun i => gain S (Y i) (P i) (Q i) (w (g i)))]
      unfold gain risk
      rw [sum_sub_distrib]

theorem risk_gap (w z : C → ℝ) :
    risk T S g Y P Q w - risk T S g Y P Q z =
      total (cellA T S g Y P Q) (cellB T S g P Q) z -
      total (cellA T S g Y P Q) (cellB T S g P Q) w := by
  rw [total_eq, total_eq]
  ring

theorem risk_bound (ha : a ∈ Set.Icc (0:ℝ) 1) :
    spread (cellA T S g Y P Q) (cellB T S g P Q) a ≤
      risk T S g Y P Q (fun _ => a) -
      risk T S g Y P Q (oracle (cellA T S g Y P Q) (cellB T S g P Q)) := by
  rw [risk_gap]
  exact refine_bound (cell_valid T S g Y P Q) ha

theorem dominates (ha : a ∈ Set.Icc (0:ℝ) 1) :
    risk T S g Y P Q (oracle (cellA T S g Y P Q) (cellB T S g P Q)) ≤
      risk T S g Y P Q (fun _ => a) :=
  sub_nonneg.mp ((spread_nonneg (cell_valid T S g Y P Q) a).trans
    (risk_bound T S g Y P Q ha))

theorem risk_exact (h : ∀ c, 0 ≤ cellA T S g Y P Q c ∧
    cellA T S g Y P Q c ≤ cellB T S g P Q c) (a : ℝ) :
    risk T S g Y P Q (fun _ => a) -
    risk T S g Y P Q (oracle (cellA T S g Y P Q) (cellB T S g P Q)) =
    spread (cellA T S g Y P Q) (cellB T S g P Q) a := by
  rw [risk_gap]
  exact refine_exact h a

theorem risk_fitted (ha : a ∈ Set.Icc (0:ℝ) 1) {u v : C → ℝ}
    (hu : ∀ c, valid (u c) (v c)) :
    spread (cellA T S g Y P Q) (cellB T S g P Q) a -
    budget (cellA T S g Y P Q) (cellB T S g P Q) u v ≤
      risk T S g Y P Q (fun _ => a) - risk T S g Y P Q (oracle u v) := by
  rw [risk_gap]
  exact fitted_bound (cell_valid T S g Y P Q) hu ha

end Rows

/-- Identical predictions in two cells with opposite binary labels. -/
def align_pair (y : ℝ) :=
  dot univ (pair y - pair (1/2)) (pair (3/4) - pair (1/2))

def move_pair := ip univ (pair (3/4) - pair (1/2))

def gain_pair (y a : ℝ) := gain univ (pair y) (pair (1/2)) (pair (3/4)) a

theorem cancel_moments :
    align_pair 1 = 1/4 ∧ align_pair 0 = -(1/4) ∧ move_pair = 1/8 ∧
    align_pair 1 + align_pair 0 = 0 := by
  norm_num [align_pair, move_pair, ip, dot, pair, Fin.sum_univ_two]

theorem cancel_constant (a : ℝ) :
    gain_pair 1 a + gain_pair 0 a = -(a^2)/4 ∧ gain_pair 1 a + gain_pair 0 a ≤ 0 := by
  obtain ⟨h₁,h₀,hb,_⟩ := cancel_moments
  have he : gain_pair 1 a + gain_pair 0 a = -(a^2)/4 := by
    unfold gain_pair
    rw [row, row]
    change quad (align_pair 1) move_pair a + quad (align_pair 0) move_pair a = _
    rw [h₁,h₀,hb]
    unfold quad
    ring
  exact ⟨he, by rw [he]; exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg _)) (by norm_num)⟩

theorem cancel_refined :
    clip (align_pair 1) move_pair = 1 ∧ clip (align_pair 0) move_pair = 0 ∧
    gain_pair 1 1 + gain_pair 0 0 = 3/8 := by
  obtain ⟨h₁,h₀,hb,_⟩ := cancel_moments
  rw [h₁,h₀,hb]
  refine ⟨one_end (by norm_num) (by norm_num), zero_end (by norm_num) (by norm_num), ?_⟩
  norm_num [gain_pair, gain, brier, ip, dot, pair, blend, Fin.sum_univ_two]

end Refine

#print axioms Refine.valid_brier
#print axioms Refine.normal
#print axioms Refine.gap
#print axioms Refine.clipped
#print axioms Refine.exact_gap
#print axioms Refine.zero_gap
#print axioms Refine.fitting
#print axioms Refine.net_bound
#print axioms Refine.spread_nonneg
#print axioms Refine.refine_bound
#print axioms Refine.refine_exact
#print axioms Refine.refine_strict
#print axioms Refine.fitted_bound
#print axioms Refine.fitted_strict
#print axioms Refine.cell_valid
#print axioms Refine.total_eq
#print axioms Refine.risk_gap
#print axioms Refine.risk_bound
#print axioms Refine.dominates
#print axioms Refine.risk_exact
#print axioms Refine.risk_fitted
#print axioms Refine.cancel_moments
#print axioms Refine.cancel_constant
#print axioms Refine.cancel_refined
