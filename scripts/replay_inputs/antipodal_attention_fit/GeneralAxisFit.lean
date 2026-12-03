import AntipodalFit

namespace KAM.AntipodalFit

open scoped BigOperators

variable {ι : Type*}

noncomputable def axisMass (d c : ℝ) : ℝ := Real.sqrt (d^2+4*c)

noncomputable def closure [Fintype ι] (d : ι → ℝ) (c : ℝ) : ℝ := ∑ i, axisMass (d i) c

noncomputable def fitMany (d : ι → ℝ) (c : ℝ) : Paired ι :=
  ⟨fun i => (axisMass (d i) c+d i)/2, fun i => (axisMass (d i) c-d i)/2⟩

theorem mass_strictly_above_signed (d c : ℝ) (hc : 0 < c) : |d| < axisMass d c := by
  unfold axisMass
  rw [←Real.sqrt_sq_eq_abs d]
  exact Real.sqrt_lt_sqrt (sq_nonneg _) (by linarith)

theorem fit_many_positive (d : ι → ℝ) (c : ℝ) (hc : 0 < c) : Positive (fitMany d c) := by
  intro i
  have hh := mass_strictly_above_signed (d i) c hc
  have hneg : -(d i) ≤ |d i| := by simpa using le_abs_self (-d i)
  constructor
  · change 0 < (axisMass (d i) c+d i)/2
    linarith
  · change 0 < (axisMass (d i) c-d i)/2
    linarith [le_abs_self (d i)]

theorem fit_many_moment (d : ι → ℝ) (c : ℝ) (i : ι) : signed (fitMany d c) i = d i := by
  unfold signed fitMany
  ring

theorem fit_many_product (d : ι → ℝ) (c : ℝ) (hc : 0 ≤ c) (i : ι) :
    (fitMany d c).plus i * (fitMany d c).minus i = c := by
  have hh : (axisMass (d i) c)^2 = (d i)^2+4*c := Real.sq_sqrt (by positivity)
  unfold fitMany
  nlinarith only [hh]

theorem fit_many_closure_mass [Fintype ι] (d : ι → ℝ) (c : ℝ) :
    mass (fitMany d c) = closure d c := by
  unfold mass fitMany closure
  apply Finset.sum_congr rfl
  intros
  ring

theorem closure_at_zero [Fintype ι] (d : ι → ℝ) : closure d 0 = ∑ i, |d i| := by
  simp [closure,axisMass,Real.sqrt_sq_eq_abs]

theorem closure_continuous [Fintype ι] (d : ι → ℝ) :
    Continuous (closure d) := by
  unfold closure axisMass
  refine continuous_finset_sum _ (fun i _ => Real.continuous_sqrt.comp ?_)
  fun_prop

theorem closure_strict_mono_on_nonneg [Fintype ι] [Nonempty ι] (d : ι → ℝ) :
    StrictMonoOn (closure d) (Set.Ici 0) := by
  intro a ha b _ hab
  have h (i : ι) : axisMass (d i) a < axisMass (d i) b := by
    unfold axisMass
    exact Real.sqrt_lt_sqrt (by have : 0 ≤ a := ha; positivity) (by linarith)
  have existsI : ∃ i : ι, i ∈ Finset.univ ∧ axisMass (d i) a < axisMass (d i) b := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    exact ⟨i,Finset.mem_univ _,h i⟩
  exact Finset.sum_lt_sum (fun i _ => (h i).le) existsI

theorem unique_positive_closure [Fintype ι] [Nonempty ι] (d : ι → ℝ)
    (inside : (∑ i, |d i|) < 1) :
    ∃! c : ℝ, 0 < c ∧ closure d c = 1 := by
  have hzero : closure d 0 < 1 := (closure_at_zero d).trans_lt inside
  have hone : 1 ≤ closure d 1 := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    have hh : 2 ≤ axisMass (d i) 1 := by
      have h := Real.sqrt_le_sqrt (show (4:ℝ) ≤ (d i)^2+4*1 by nlinarith [sq_nonneg (d i)])
      have hfour : Real.sqrt (4:ℝ) = 2 := by rw [show (4:ℝ) = 2^2 by norm_num, Real.sqrt_sq (by norm_num)]
      rwa [hfour] at h
    have hb : axisMass (d i) 1 ≤ closure d 1 :=
      Finset.single_le_sum (f := fun i => axisMass (d i) 1)
        (fun j _ => Real.sqrt_nonneg _) (Finset.mem_univ i)
    linarith
  have h := intermediate_value_Icc (show (0:ℝ) ≤ 1 by norm_num) (closure_continuous d).continuousOn
  obtain ⟨c,hc,he⟩ := h ⟨hzero.le,hone⟩
  have hpos : 0 < c := by
    have hn : (0:ℝ) ≠ c := fun eq => hzero.ne (eq ▸ he)
    exact lt_of_le_of_ne hc.1 hn
  refine ⟨c,⟨hpos,he⟩,?_⟩
  intro x hx
  rcases lt_trichotomy x c with hlt | eq | hgt
  · have hxc := closure_strict_mono_on_nonneg d hx.1.le hpos.le hlt
    rw [hx.2,he] at hxc
    exact (lt_irrefl _ hxc).elim
  · exact eq
  · have hcx := closure_strict_mono_on_nonneg d hpos.le hx.1.le hgt
    rw [hx.2,he] at hcx
    exact (lt_irrefl _ hcx).elim

theorem normalized_target_feasible_many [Fintype ι] [Nonempty ι] (p : Paired ι)
    (hp : Positive p) (hm : mass p = 1) : (∑ i, |signed p i|) < 1 := by
  rw [←hm]
  have h (i : ι) : |signed p i| < p.plus i + p.minus i := by
    unfold signed
    exact abs_lt.mpr ⟨by linarith [(hp i).1],by linarith [(hp i).2]⟩
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact Finset.sum_lt_sum (fun j _ => (h j).le) ⟨i,Finset.mem_univ _,h i⟩

theorem fit_many_optimum [Fintype ι] [Nonempty ι] (p : Paired ι)
    (hp : Positive p) (hm : mass p = 1) :
    ∃ c : ℝ, 0 < c ∧ closure (signed p) c = 1 ∧
      (∀ k, 0 < k → closure (signed p) k = 1 → k = c) ∧
      let q := fitMany (signed p) c
      Positive q ∧ mass q = 1 ∧ q = dotRow (query q) ∧
        ∀ w, forwardKL p q ≤ forwardKL p (dotRow w) ∧
             (forwardKL p q = forwardKL p (dotRow w) ↔ w = query q) := by
  obtain ⟨c,hc,unique⟩ := unique_positive_closure (signed p) (normalized_target_feasible_many p hp hm)
  let q := fitMany (signed p) c
  have hq := fit_many_positive (signed p) c hc.1
  have hqMass : mass q = 1 := (fit_many_closure_mass _ _).trans hc.2
  have moment (i : ι) : signed p i = signed q i := (fit_many_moment (signed p) c i).symm
  exact ⟨c,hc.1,hc.2,fun d a b => unique d ⟨a,b⟩,hq,hqMass,
    paired_product_unique_forward_KL p q hq hm hqMass moment c (fit_many_product _ _ hc.1.le)⟩

end KAM.AntipodalFit
