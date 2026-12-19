import Learning
open Real Finset
noncomputable section
namespace DonorMetric
variable {J V K D : Type*} [Fintype J] [Fintype V] [Fintype K] [Fintype D]

def project (U : K → D → ℝ) (v : D → ℝ) (k : K) := ∑ d, U k d * v d
def gaussian (z : J → D → ℝ) (U : K → D → ℝ) (j : J) :=
  ∑ k, -(project U (z j) k)^2 / 2
def perturb (U H : K → D → ℝ) (x : ℝ) (k : K) (d : D) := U k d + x * H k d
def push (z : J → D → ℝ) (U H : K → D → ℝ) (j : J) :=
  ∑ k, -(project U (z j) k * project H (z j) k)
def pull (z : J → D → ℝ) (U : K → D → ℝ) (g : J → ℝ) (k : K) (d : D) :=
  -(∑ e, U k e * (∑ j, g j * (z j e * z j d)))
def contract (A H : K → D → ℝ) := ∑ k, ∑ d, A k d * H k d

variable (z : J → D → ℝ) (U H : K → D → ℝ)

omit [Fintype D] [Fintype K] in
theorem perturb_zero : perturb U H 0 = U := by
  funext k d
  simp [perturb]

omit [Fintype K] in
theorem project_deriv (v : D → ℝ) (k : K) :
    HasDerivAt (fun x => project (perturb U H x) v k) (project H v k) 0 :=
  HasDerivAt.fun_sum (u := univ)
    (fun d _ => (along_deriv (U k) (H k) 0 d).mul_const (v d))

omit [Fintype J] in
theorem gaussian_deriv (j : J) :
    HasDerivAt (fun x => gaussian z (perturb U H x) j) (push z U H j) 0 := by
  have hh (k : K) : HasDerivAt (fun x => -(project (perturb U H x) (z j) k)^2 / 2)
      (-(project U (z j) k * project H (z j) k)) 0 := by
    refine (((project_deriv U H (z j) k).pow 2).neg.div_const 2).congr_deriv ?_
    rw [perturb_zero]
    norm_num
    ring
  exact HasDerivAt.fun_sum (u := univ) (fun k _ => hh k)

omit [Fintype K] in
theorem pull_entry (g : J → ℝ) (k : K) (d : D) :
    pull z U g k d = ∑ j, -(g j * project U (z j) k * z j d) := by
  simp only [pull, project, mul_sum, sum_mul, sum_neg_distrib]
  rw [sum_comm (s := (univ : Finset D)) (t := (univ : Finset J))]
  congr 1
  apply sum_congr rfl
  intro j _
  apply sum_congr rfl
  intro e _
  ring

theorem adjoint (g : J → ℝ) :
    (∑ j, g j * push z U H j) = contract (pull z U g) H := by
  simp only [contract, pull_entry, push, sum_mul, mul_sum]
  rw [sum_comm (s := (univ : Finset J)) (t := (univ : Finset K))]
  apply sum_congr rfl
  intro k _
  rw [sum_comm (s := (univ : Finset D)) (t := (univ : Finset J))]
  apply sum_congr rfl
  intro j _
  rw [show project H (z j) k = ∑ d, H k d * z j d from rfl, mul_sum,
    ← sum_neg_distrib, mul_sum]
  apply sum_congr rfl
  intro d _
  ring

variable [Nonempty J] [Nonempty V]
variable (b : V → ℝ) (u : J → V → ℝ) (a : ℝ) (y : V)

theorem metric_deriv :
    HasDerivAt (fun x => gain b u a y (gaussian z (perturb U H x)))
      (contract (pull z U (grad b u a y (gaussian z U))) H) 0 := by
  refine (gain_path b u a y (s := fun x => gaussian z (perturb U H x))
    (gaussian_deriv z U H)).congr_deriv ?_
  rw [perturb_zero, adjoint]

theorem zero_stationary :
    HasDerivAt (fun x => gain b u a y (gaussian z (perturb 0 H x))) 0 0 := by
  refine (metric_deriv z 0 H b u a y).congr_deriv ?_
  simp [contract, pull]

omit [Nonempty V] in
theorem zero_baseline : gain b u a y (gaussian z (0 : K → D → ℝ)) = 0 := by
  have h0 : gaussian z (0 : K → D → ℝ) = fun _ => 0 := by
    funext j
    simp [gaussian, project]
  rw [h0, uniform_baseline]

theorem metric_entry [DecidableEq K] [DecidableEq D] (k : K) (d : D) :
    HasDerivAt (fun x => gain b u a y (gaussian z
      (perturb U (fun l e => if l = k then (if e = d then 1 else 0) else 0) x)))
      (pull z U (grad b u a y (gaussian z U)) k d) 0 := by
  refine (metric_deriv z U _ b u a y).congr_deriv ?_
  simp [contract, mul_ite, sum_ite_irrel]

end DonorMetric
#print axioms DonorMetric.perturb_zero
#print axioms DonorMetric.project_deriv
#print axioms DonorMetric.gaussian_deriv
#print axioms DonorMetric.pull_entry
#print axioms DonorMetric.adjoint
#print axioms DonorMetric.metric_deriv
#print axioms DonorMetric.zero_stationary
#print axioms DonorMetric.zero_baseline
#print axioms DonorMetric.metric_entry
