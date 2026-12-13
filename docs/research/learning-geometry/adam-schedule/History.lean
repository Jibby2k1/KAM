import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Fixed scalar optimizer inputs, indexed from zero. Step t consumes g (t-1). -/
namespace History
noncomputable section
def ema (β : ℝ) (g : ℕ → ℝ) (x : ℝ) : ℕ → ℝ
  | 0 => x
  | n+1 => β * ema β g x n + (1-β)*g n

def second (β : ℝ) (g : ℕ → ℝ) (x : ℝ) := ema β (fun i => (g i)^2) x

theorem linear (β k : ℝ) (g : ℕ → ℝ) (n : ℕ) :
    ema β (fun i => k*g i) 0 n = k * ema β g 0 n := by
  induction n with
  | zero => simp [ema]
  | succ n ih => rw [ema, ema, ih]; ring

theorem quadratic (β k : ℝ) (g : ℕ → ℝ) (n : ℕ) :
    second β (fun i => k*g i) 0 n = k^2 * second β g 0 n := by
  simp only [second,mul_pow]
  exact linear β (k^2) _ _

theorem inheritance (β x y : ℝ) (g : ℕ → ℝ) (n : ℕ) :
    ema β g y n - ema β g x n = β^n*(y-x) := by
  induction n with
  | zero => simp [ema]
  | succ n ih =>
    rw [ema,ema,pow_succ]
    linear_combination β * ih

theorem feedback (β x y : ℝ) (g h : ℕ → ℝ) (n : ℕ) :
    ema β h y n - ema β g x n = β^n*(y-x) + ema β (fun i => h i-g i) 0 n := by
  induction n with
  | zero => simp [ema]
  | succ n ih =>
    rw [ema,ema,ema,pow_succ]
    linear_combination β * ih

/-- Exact inherited contribution plus innovations for any continuation.
The two post-switch sequences are allowed to differ. -/
theorem transplant (β γ k : ℝ) (warm g h : ℕ → ℝ) (n : ℕ) :
    let m := ema β warm 0 32
    let v := second γ warm 0 32
    let donor := fun i => k*warm i
    ema β h (ema β donor 0 32) n - ema β g m n =
      β^n * (k-1)*m + ema β (fun i => h i-g i) 0 n ∧
    second γ h (second γ donor 0 32) n - second γ g v n =
      γ^n * (k^2-1)*v + ema γ (fun i => (h i)^2-(g i)^2) 0 n := by
  dsimp only
  rw [linear,quadratic,feedback]
  constructor
  · ring
  · change ema γ (fun i => (h i)^2) _ _ - ema γ (fun i => (g i)^2) _ _ = _
    rw [feedback]
    ring

theorem fixed_tape (β γ k : ℝ) (warm g : ℕ → ℝ) (n : ℕ) :
    let m := ema β warm 0 32
    let v := second γ warm 0 32
    let donor := fun i => k*warm i
    ema β g (ema β donor 0 32) n - ema β g m n = β^n*(k-1)*m ∧
    second γ g (second γ donor 0 32) n - second γ g v n = γ^n*(k^2-1)*v := by
  dsimp only
  rw [linear,quadratic,inheritance]
  constructor
  · ring
  · change ema γ (fun i => (g i)^2) _ _ - ema γ (fun i => (g i)^2) _ _ = _
    rw [inheritance]
    ring

def normalized (m v ε : ℝ) := m / (Real.sqrt v + ε)

def update (β γ : ℝ) (t : ℕ) (ε m v : ℝ) :=
  normalized (m/(1-β^t)) (v/(1-γ^t)) ε

def next (θ η wd u : ℝ) := (1-η*wd)*θ-η*u

theorem decay (x y η wd u v : ℝ) :
    next y η wd v - next x η wd u =
      (1-η*wd)*(y-x) - η*(v-u) := by
  unfold next
  ring

theorem rescale (m v ε k : ℝ) (hk : 0 < k) :
    normalized (k*m) (k^2*v) ε = normalized m v (ε/k) := by
  unfold normalized
  rw [Real.sqrt_mul (sq_nonneg k),Real.sqrt_sq hk.le]
  rw [show k*Real.sqrt v + ε = k*(Real.sqrt v + ε/k) by
    rw [mul_add, mul_div_cancel₀ _ hk.ne']]
  rw [mul_div_mul_left _ _ hk.ne']

theorem scaled_update (β γ : ℝ) (t : ℕ) (m v ε k : ℝ) (hk : 0 < k) :
    update β γ t ε (k*m) (k^2*v) = update β γ t (ε/k) m v := by
  unfold update
  rw [mul_div_assoc, mul_div_assoc, rescale _ _ _ k hk]

theorem equal_iff (m v ε dm dv : ℝ) (hv : 0 < Real.sqrt v+ε)
    (hw : 0 < Real.sqrt (v+dv)+ε) :
    normalized (m+dm) (v+dv) ε = normalized m v ε ↔
      dm*(Real.sqrt v+ε) = m*(Real.sqrt (v+dv)-Real.sqrt v) := by
  unfold normalized
  rw [div_eq_div_iff hw.ne' hv.ne']
  constructor <;> intro h <;> linarith

theorem scaled_equal_iff (m v ε k : ℝ) (hk : 0 < k) (hv : 0 < v) (he : 0 ≤ ε) :
    normalized (k*m) (k^2*v) ε = normalized m v ε ↔
    m = 0 ∨ ε = 0 ∨ k = 1 := by
  rw [rescale m v ε k hk]
  have hv' := Real.sqrt_pos_of_pos hv
  unfold normalized
  rw [div_eq_div_iff (by positivity) (by positivity)]
  constructor
  · intro h
    have eq : m*(ε*(k-1)) = 0 := by
      field_simp at h
      linarith
    simpa [mul_eq_zero,sub_eq_zero] using eq
  · rintro (h|h|h) <;> simp [h]

/-- The only nonzero warmup input is at step 32. -/
def pulse (i : ℕ) : ℝ := if i = 31 then 1 else 0

theorem zero_prefix (β : ℝ) (g : ℕ → ℝ) (n : ℕ) (h : ∀ i < n, g i = 0) :
    ema β g 0 n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [ema,ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]
    ring

theorem pulse_state (β γ : ℝ) :
    ema β pulse 0 32 = 1-β ∧ second γ pulse 0 32 = 1-γ := by
  have z : ∀ i < 31, pulse i = 0 := by
    intro i hi
    simp [pulse,hi.ne]
  have z' : ∀ i < 31, (pulse i)^2 = 0 := by
    intro i hi
    simp [z i hi]
  rw [second,ema,zero_prefix _ _ _ z,ema,zero_prefix _ _ _ z']
  norm_num [pulse]

def nextGrad (_ : ℕ) : ℝ := -(27/40)
def postM (k : ℝ) := ema (9/10) nextGrad (ema (9/10) (fun i => k*pulse i) 0 32) 1
def postV (k : ℝ) := second (19/20) nextGrad (second (19/20) (fun i => k*pulse i) 0 32) 1

theorem post_state (k : ℝ) :
    postM k = 9*k/100 - 27/400 ∧ postV k = 19*k^2/400 + 729/32000 := by
  unfold postM postV
  rw [linear,quadratic,(pulse_state (9/10) (19/20)).1,(pulse_state (9/10) (19/20)).2]
  simp only [second,ema,nextGrad]
  constructor <;> ring

theorem sign_flip {ε : ℝ} (he : 0 ≤ ε) :
    update (9/10) (19/20) 33 ε (postM (1/2)) (postV (1/2)) < 0 ∧
    0 < update (9/10) (19/20) 33 ε (postM 1) (postV 1) := by
  unfold update normalized
  rw [(post_state (1/2)).1, (post_state (1/2)).2, (post_state 1).1, (post_state 1).2]
  constructor
  · apply div_neg_of_neg_of_pos
    · norm_num
    · exact add_pos_of_pos_of_nonneg (Real.sqrt_pos_of_pos (by norm_num)) he
  · apply div_pos
    · norm_num
    · exact add_pos_of_pos_of_nonneg (Real.sqrt_pos_of_pos (by norm_num)) he

end
end History
#print axioms History.linear
#print axioms History.quadratic
#print axioms History.inheritance
#print axioms History.feedback
#print axioms History.transplant
#print axioms History.fixed_tape
#print axioms History.decay
#print axioms History.rescale
#print axioms History.scaled_update
#print axioms History.equal_iff
#print axioms History.scaled_equal_iff
#print axioms History.zero_prefix
#print axioms History.pulse_state
#print axioms History.post_state
#print axioms History.sign_flip
