import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

namespace KAM.SecantRanking

open scoped InnerProductSpace BigOperators

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

def Symmetric (A : V →ₗ[ℝ] V) : Prop := ∀ x y, ⟪x, A y⟫_ℝ = ⟪y, A x⟫_ℝ

def NonnegBound (A : V →ₗ[ℝ] V) (L : ℝ) : Prop :=
  ∀ x, 0 ≤ ⟪x, A x⟫_ℝ ∧ ⟪x, A x⟫_ℝ ≤ L*‖x‖^2

private theorem unit_off_diagonal (A : V →ₗ[ℝ] V) (L : ℝ) (sym : Symmetric A)
    (hb : NonnegBound A L) (u v : V) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    L/2 * (⟪u,v⟫_ℝ - 1) ≤ ⟪u,A v⟫_ℝ ∧
    ⟪u,A v⟫_ℝ ≤ L/2 * (⟪u,v⟫_ℝ + 1) := by
  have hp := hb (u+v)
  have hm := hb (u-v)
  rw [← real_inner_self_eq_norm_sq] at hp hm
  simp only [map_add, map_sub, inner_add_left, inner_add_right, inner_sub_left, inner_sub_right,
    ← sym u v, real_inner_comm u v, real_inner_self_eq_norm_sq, hu,hv,one_pow] at hp hm
  constructor <;> nlinarith only [hp.1,hp.2,hm.1,hm.2]

noncomputable def unit (u : V) : V := ‖u‖⁻¹ • u

private theorem norm_unit (u : V) (hu : u ≠ 0) : ‖unit u‖ = 1 := by
  rw [unit, norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg u)),
    inv_mul_cancel₀ (norm_ne_zero_iff.mpr hu)]

private theorem recover_unit (u : V) (hu : u ≠ 0) : ‖u‖ • unit u = u := by
  rw [unit, smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hu), one_smul]

private theorem unit_dot (u v : V) (hu : u ≠ 0) (hv : v ≠ 0) :
    ⟪u,v⟫_ℝ = (‖u‖ * ‖v‖) * ⟪unit u,unit v⟫_ℝ := by
  conv_lhs => rw [← recover_unit u hu, ← recover_unit v hv]
  rw [real_inner_smul_right, real_inner_smul_left]
  ring

private theorem unit_bilinear (A : V →ₗ[ℝ] V) (u v : V) (hu : u ≠ 0) (hv : v ≠ 0) :
    ⟪u,A v⟫_ℝ = (‖u‖ * ‖v‖) * ⟪unit u,A (unit v)⟫_ℝ := by
  conv_lhs => rw [← recover_unit u hu, ← recover_unit v hv]
  rw [map_smul, real_inner_smul_right, real_inner_smul_left]
  ring

theorem off_diagonal_interval (A : V →ₗ[ℝ] V) (L : ℝ) (sym : Symmetric A)
    (hb : NonnegBound A L) (u v : V) :
    L/2 * (⟪u,v⟫_ℝ - ‖u‖*‖v‖) ≤ ⟪u,A v⟫_ℝ ∧
    ⟪u,A v⟫_ℝ ≤ L/2 * (⟪u,v⟫_ℝ + ‖u‖*‖v‖) := by
  by_cases hu : u = 0
  · simp [hu]
  by_cases hv : v = 0
  · simp [hv]
  have hbnd := unit_off_diagonal A L sym hb (unit u) (unit v) (norm_unit u hu) (norm_unit v hv)
  have hpos := mul_nonneg (norm_nonneg u) (norm_nonneg v)
  rw [unit_dot u v hu hv, unit_bilinear A u v hu hv]
  constructor
  · have h := mul_le_mul_of_nonneg_left hbnd.1 hpos
    nlinarith only [h]
  · have h := mul_le_mul_of_nonneg_left hbnd.2 hpos
    nlinarith only [h]

noncomputable def rankOne (L : ℝ) (z : V) : V →ₗ[ℝ] V where
  toFun x := (L / ⟪z,z⟫_ℝ * ⟪z,x⟫_ℝ) • z
  map_add' := by
    intro x y
    rw [inner_add_right, mul_add, add_smul]
  map_smul' := by
    intro a x
    rw [RingHom.id_apply, real_inner_smul_right, smul_smul]
    congr 1
    ring

theorem rank_one_image (L : ℝ) (z x : V) :
    ∃ c : ℝ, rankOne L z x = c • z :=
  ⟨L / ⟪z,z⟫_ℝ * ⟪z,x⟫_ℝ,rfl⟩

theorem rank_one_symmetric (L : ℝ) (z : V) : Symmetric (rankOne L z) := by
  intro x y
  change ⟪x, (L / ⟪z,z⟫_ℝ * ⟪z,y⟫_ℝ) • z⟫_ℝ =
         ⟪y, (L / ⟪z,z⟫_ℝ * ⟪z,x⟫_ℝ) • z⟫_ℝ
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_comm x z, real_inner_comm y z]
  ring

theorem rank_one_bounded (L : ℝ) (hL : 0 ≤ L) (z : V) : NonnegBound (rankOne L z) L := by
  intro x
  change 0 ≤ ⟪x, (L / ⟪z,z⟫_ℝ * ⟪z,x⟫_ℝ) • z⟫_ℝ ∧
    ⟪x, (L / ⟪z,z⟫_ℝ * ⟪z,x⟫_ℝ) • z⟫_ℝ ≤ L * ‖x‖^2
  rw [real_inner_smul_right, ← real_inner_comm x z, real_inner_self_eq_norm_sq,
    show ∀ a b : ℝ, a*b*b = a*b^2 by intros; ring]
  have ha : 0 ≤ L/‖z‖^2 := by positivity
  refine ⟨mul_nonneg ha (sq_nonneg _),?_⟩
  by_cases hz : z = 0
  · simpa [hz] using mul_nonneg hL (sq_nonneg ‖x‖)
  have hc := pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm z x) 2
  rw [sq_abs, mul_pow] at hc
  have hzz : ‖z‖^2 ≠ 0 := pow_ne_zero _ (norm_ne_zero_iff.mpr hz)
  calc
    _ ≤ L/‖z‖^2 * (‖z‖^2 * ‖x‖^2) := mul_le_mul_of_nonneg_left hc ha
    _ = L*‖x‖^2 := by rw [← mul_assoc, div_mul_cancel₀ _ hzz]

private theorem unit_upper_witness (L : ℝ) (u v : V) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    ⟪u,rankOne L (u+v) v⟫_ℝ = L/2 * (⟪u,v⟫_ℝ + 1) := by
  change ⟪u,(L / ⟪u+v,u+v⟫_ℝ * ⟪u+v,v⟫_ℝ) • (u+v)⟫_ℝ = _
  rw [real_inner_smul_right]
  simp only [inner_add_left, inner_add_right, real_inner_comm u v, real_inner_self_eq_norm_sq,
    hu,hv,one_pow]
  by_cases h : ⟪u,v⟫_ℝ + 1 = 0
  · rw [h]
    ring
  · have h2 : (1 + ⟪u,v⟫_ℝ + (⟪u,v⟫_ℝ+1)) ≠ 0 := by
      intro z
      exact h (by linarith)
    field_simp [h2]
    ring

theorem off_diagonal_upper_attained (L : ℝ) (hL : 0 ≤ L) (u v : V) :
    ∃ z : V, NonnegBound (rankOne L z) L ∧ Symmetric (rankOne L z) ∧
      ⟪u,rankOne L z v⟫_ℝ = L/2 * (⟪u,v⟫_ℝ + ‖u‖*‖v‖) := by
  by_cases hu : u = 0
  · exact ⟨0,rank_one_bounded L hL 0,rank_one_symmetric L 0,by simp [hu]⟩
  by_cases hv : v = 0
  · exact ⟨0,rank_one_bounded L hL 0,rank_one_symmetric L 0,by simp [hv]⟩
  let z := unit u + unit v
  refine ⟨z,rank_one_bounded L hL z,rank_one_symmetric L z,?_⟩
  rw [unit_dot u v hu hv, unit_bilinear _ u v hu hv,
    unit_upper_witness L (unit u) (unit v) (norm_unit u hu) (norm_unit v hv)]
  ring

theorem off_diagonal_lower_attained (L : ℝ) (hL : 0 ≤ L) (u v : V) :
    ∃ z : V, NonnegBound (rankOne L z) L ∧ Symmetric (rankOne L z) ∧
      ⟪u,rankOne L z v⟫_ℝ = L/2 * (⟪u,v⟫_ℝ - ‖u‖*‖v‖) := by
  obtain ⟨z,hb,hs,eq⟩ := off_diagonal_upper_attained L hL u (-v)
  refine ⟨z,hb,hs,?_⟩
  rw [map_neg, inner_neg_right, inner_neg_right, norm_neg] at eq
  linarith

private theorem inverse_variational_gap (H K : V →ₗ[ℝ] V) (sym : Symmetric H)
    (right : ∀ v, H (K v) = v) (v z : V) :
    ⟪v,K v⟫_ℝ - (2*⟪v,z⟫_ℝ - ⟪z,H z⟫_ℝ) = ⟪z-K v,H (z-K v)⟫_ℝ := by
  rw [map_sub, right, inner_sub_left, inner_sub_right, inner_sub_right,
    ← sym z (K v), right, real_inner_comm (K v) v, real_inner_comm z v]
  ring

theorem inverse_symmetric (H K : V →ₗ[ℝ] V) (sym : Symmetric H)
    (right : ∀ v, H (K v) = v) : Symmetric K := by
  intro u v
  exact calc
    ⟪u,K v⟫_ℝ = ⟪H (K u), K v⟫_ℝ := by rw [right u]
    _ = ⟪K v, H (K u)⟫_ℝ := real_inner_comm _ _
    _ = ⟪K u, H (K v)⟫_ℝ := (sym (K u) (K v)).symm
    _ = ⟪v,K u⟫_ℝ := by rw [right v, real_inner_comm]

theorem inverse_quadratic_bounds (H K : V →ₗ[ℝ] V) (ρ : ℝ) (hρ : 0 < ρ)
    (sym : Symmetric H) (right : ∀ v, H (K v) = v)
    (bracket : ∀ x, ρ*‖x‖^2 ≤ ⟪x,H x⟫_ℝ ∧ ⟪x,H x⟫_ℝ ≤ ‖x‖^2) (v : V) :
    ‖v‖^2 ≤ ⟪v,K v⟫_ℝ ∧ ⟪v,K v⟫_ℝ ≤ ‖v‖^2/ρ := by
  constructor
  · have hgap := inverse_variational_gap H K sym right v v
    rw [real_inner_self_eq_norm_sq] at hgap
    have hr := (bracket (v-K v)).1
    have hnonneg := mul_nonneg hρ.le (sq_nonneg ‖v-K v‖)
    linarith only [hgap, hr, hnonneg, (bracket v).2]
  · apply (le_div_iff₀ hρ).2
    have hq := (bracket (K v)).1
    rw [right, real_inner_comm v (K v)] at hq
    have hprod := mul_le_mul_of_nonneg_left hq hρ.le
    have hp : 0 ≤ ⟪v-ρ • K v,v-ρ • K v⟫_ℝ := real_inner_self_nonneg
    simp only [inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
      real_inner_self_eq_norm_sq, real_inner_comm v (K v), norm_smul, Real.norm_eq_abs,
      abs_of_nonneg hρ.le, mul_pow] at hp
    nlinarith only [hprod, hp]

theorem inverse_correction (H K : V →ₗ[ℝ] V) (ρ : ℝ) (hρ : 0 < ρ)
    (sym : Symmetric H) (right : ∀ v, H (K v) = v)
    (bracket : ∀ x, ρ*‖x‖^2 ≤ ⟪x,H x⟫_ℝ ∧ ⟪x,H x⟫_ℝ ≤ ‖x‖^2) :
    Symmetric (K-LinearMap.id) ∧ NonnegBound (K-LinearMap.id) (1/ρ-1) := by
  constructor
  · intro u v
    simp only [LinearMap.sub_apply, LinearMap.id_apply, inner_sub_right,
      ← inverse_symmetric H K sym right u v, ← real_inner_comm u v]
  · intro v
    have hb := inverse_quadratic_bounds H K ρ hρ sym right bracket v
    simp only [LinearMap.sub_apply, LinearMap.id_apply, inner_sub_right, real_inner_self_eq_norm_sq]
    rw [sub_mul, one_div_mul_eq_div, one_mul]
    exact ⟨by linarith only [hb.1],by linarith only [hb.2]⟩

theorem fitted_role_interval (H K : V →ₗ[ℝ] V) (ρ : ℝ) (hρ : 0 < ρ)
    (sym : Symmetric H) (right : ∀ v, H (K v) = v)
    (bracket : ∀ x, ρ*‖x‖^2 ≤ ⟪x,H x⟫_ℝ ∧ ⟪x,H x⟫_ℝ ≤ ‖x‖^2) (u v : V) :
    let L := 1/ρ-1
    (1+L/2)*⟪u,v⟫_ℝ - L/2*‖u‖*‖v‖ ≤ ⟪u,K v⟫_ℝ ∧
    ⟪u,K v⟫_ℝ ≤ (1+L/2)*⟪u,v⟫_ℝ + L/2*‖u‖*‖v‖ := by
  obtain ⟨hs,hb⟩ := inverse_correction H K ρ hρ sym right bracket
  have e := off_diagonal_interval (K-LinearMap.id) (1/ρ-1) hs hb u v
  simp only [LinearMap.sub_apply, LinearMap.id_apply, inner_sub_right] at e
  dsimp only
  constructor <;> nlinarith only [e.1,e.2]

theorem certified_positive_role (H K : V →ₗ[ℝ] V) (ρ : ℝ) (hρ : 0 < ρ)
    (sym : Symmetric H) (right : ∀ v, H (K v) = v)
    (bracket : ∀ x, ρ*‖x‖^2 ≤ ⟪x,H x⟫_ℝ ∧ ⟪x,H x⟫_ℝ ≤ ‖x‖^2)
    (u v : V) (cert : (1-ρ)*‖u‖*‖v‖ < (1+ρ)*⟪u,v⟫_ℝ) :
    0 < ⟪u,K v⟫_ℝ := by
  have p := (fitted_role_interval H K ρ hρ sym right bracket u v).1
  have hpos : 0 < 2*ρ := by positivity
  apply (mul_pos_iff_of_pos_left hpos).mp
  have hm := mul_le_mul_of_nonneg_left p hpos.le
  field_simp [hρ.ne'] at hm
  nlinarith only [hm,cert]

theorem certified_negative_role (H K : V →ₗ[ℝ] V) (ρ : ℝ) (hρ : 0 < ρ)
    (sym : Symmetric H) (right : ∀ v, H (K v) = v)
    (bracket : ∀ x, ρ*‖x‖^2 ≤ ⟪x,H x⟫_ℝ ∧ ⟪x,H x⟫_ℝ ≤ ‖x‖^2)
    (u v : V) (cert : (1+ρ)*⟪u,v⟫_ℝ < -(1-ρ)*‖u‖*‖v‖) :
    ⟪u,K v⟫_ℝ < 0 := by
  have h : (1-ρ)*‖-u‖*‖v‖ < (1+ρ)*⟪-u,v⟫_ℝ := by
    rw [norm_neg,inner_neg_left]
    nlinarith only [cert]
  have hp := certified_positive_role H K ρ hρ sym right bracket (-u) v h
  rwa [inner_neg_left,neg_pos] at hp

noncomputable def whiten (W H : V →ₗ[ℝ] V) : V →ₗ[ℝ] V := W.comp (H.comp W)

theorem whiten_bilinear (W H : V →ₗ[ℝ] V) (symW : Symmetric W) (x y : V) :
    ⟪x,whiten W H y⟫_ℝ = ⟪W x,H (W y)⟫_ℝ := by
  change ⟪x,W (H (W y))⟫_ℝ = _
  rw [symW x (H (W y)),real_inner_comm]

theorem whiten_relative_bracket (F H W : V →ₗ[ℝ] V) (ρ : ℝ)
    (symW : Symmetric W) (symH : Symmetric H)
    (standard : ∀ x, ⟪W x,F (W x)⟫_ℝ = ‖x‖^2)
    (relative : ∀ x, ρ*⟪x,F x⟫_ℝ ≤ ⟪x,H x⟫_ℝ ∧ ⟪x,H x⟫_ℝ ≤ ⟪x,F x⟫_ℝ) :
    Symmetric (whiten W H) ∧
    ∀ x, ρ*‖x‖^2 ≤ ⟪x,whiten W H x⟫_ℝ ∧ ⟪x,whiten W H x⟫_ℝ ≤ ‖x‖^2 := by
  constructor
  · intro u v
    rw [whiten_bilinear _ _ symW,whiten_bilinear _ _ symW]
    exact symH _ _
  · intro x
    rw [whiten_bilinear _ _ symW,← standard x]
    exact relative _

/-- The held functional takes the same value under independently whitened roles and forces. -/
theorem whitened_fit_readout (W S H K : V →ₗ[ℝ] V)
    (symW : Symmetric W) (ws : ∀ x, W (S x) = x)
    (left : ∀ x, K (whiten W H x) = x)
    (a force delta : V) (solve : H delta = force) :
    ⟪W a,K (W force)⟫_ℝ = ⟪a,delta⟫_ℝ := by
  have h : whiten W H (S delta) = W force := by
    change W (H (W (S delta))) = W force
    rw [ws,solve]
  rw [← h,left,real_inner_comm,symW _ _,ws,real_inner_comm]

theorem active_normal_difference (H : V →ₗ[ℝ] V)
    (wPlus wMinus dPlus dMinus gPlus gMinus : V) (mulPlus mulMinus : ℝ)
    (hsec : gPlus-gMinus = H (wPlus-wMinus))
    (hPlus : dPlus = gPlus+mulPlus • wPlus) (hMinus : dMinus = gMinus+mulMinus • wMinus) :
    H (wPlus-wMinus) = (dPlus-dMinus)-(mulPlus • wPlus-mulMinus • wMinus) := by
  rw [← hsec,hPlus,hMinus]
  abel

end KAM.SecantRanking
