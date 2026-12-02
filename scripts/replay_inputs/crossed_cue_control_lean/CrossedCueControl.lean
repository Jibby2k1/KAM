import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.CrossedCueControl

abbrev Signs := Bool × Bool × Bool × Bool

def encode (s : Signs) : Signs :=
  (s.1, xor s.1 s.2.1, xor s.1 s.2.2.1, xor s.2.1 s.2.2.2)

def decode (p : Signs) : Signs :=
  (p.1, xor p.1 p.2.1, xor p.1 p.2.2.1, xor (xor p.1 p.2.1) p.2.2.2)

def trueFirst (s : Signs) : Bool := xor s.1 s.2.1
def trueSecond (s : Signs) : Bool := xor s.2.2.1 s.2.2.2
def crossedFirst (s : Signs) : Bool := xor s.1 s.2.2.1
def crossedSecond (s : Signs) : Bool := xor s.2.1 s.2.2.2
def sign (b : Bool) : ℝ := if b then -1 else 1

theorem decode_encode (s : Signs) : decode (encode s) = s := by
  rcases s with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> decide

theorem encode_decode (p : Signs) : encode (decode p) = p := by
  rcases p with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> decide

theorem uniform_relabeling_bijective : Function.Bijective encode :=
  ⟨Function.LeftInverse.injective decode_encode, Function.RightInverse.surjective encode_decode⟩

theorem true_first_coordinates (a b c d : Bool) : trueFirst (decode (a,b,c,d)) = b := by
  cases a <;> cases b <;> simp [decode, trueFirst]

theorem true_second_coordinates (a b c d : Bool) : trueSecond (decode (a,b,c,d)) = xor b (xor c d) := by
  cases a <;> cases b <;> cases c <;> cases d <;> decide

theorem crossed_coordinates (a b c d : Bool) :
    crossedFirst (decode (a,b,c,d)) = c ∧ crossedSecond (decode (a,b,c,d)) = d := by
  cases a <;> cases b <;> cases c <;> cases d <;> decide

theorem joint_parity_shared (s : Signs) :
    xor (trueFirst s) (trueSecond s) = xor (crossedFirst s) (crossedSecond s) := by
  rcases s with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> decide

theorem true_first_balanced_at_fixed_crossed (a c d : Bool) :
    trueFirst (decode (a,false,c,d)) ≠ trueFirst (decode (a,true,c,d)) := by
  rw [true_first_coordinates, true_first_coordinates]
  decide

theorem true_second_balanced_at_fixed_crossed (a c d : Bool) :
    trueSecond (decode (a,false,c,d)) ≠ trueSecond (decode (a,true,c,d)) := by
  rw [true_second_coordinates, true_second_coordinates]
  cases c <;> cases d <;> decide

def signal (u v : ℝ) (s : Signs) : ℝ :=
  u * sign (trueFirst s) + v * sign (trueSecond s)

theorem signal_is_remaining_sign_times_known_amplitude (u v : ℝ) (a b c d : Bool) :
    signal u v (decode (a,b,c,d)) = sign b * (u + v * sign (xor c d)) := by
  rw [signal, true_first_coordinates, true_second_coordinates]
  cases b <;> cases c <;> cases d <;> simp [sign, xor] <;> ring

theorem correct_target_centered_at_fixed_crossed (u v : ℝ) (a c d : Bool) :
    signal u v (decode (a,false,c,d)) + signal u v (decode (a,true,c,d)) = 0 := by
  rw [signal_is_remaining_sign_times_known_amplitude, signal_is_remaining_sign_times_known_amplitude]
  simp [sign]
  ring

theorem risk_at_fixed_crossed (u v p : ℝ) (a c d : Bool) :
    ((signal u v (decode (a,false,c,d)) - p)^2 + (signal u v (decode (a,true,c,d)) - p)^2) / 2 =
      (u + v * sign (xor c d))^2 + p^2 := by
  rw [signal_is_remaining_sign_times_known_amplitude, signal_is_remaining_sign_times_known_amplitude]
  simp only [sign, Bool.false_eq_true, if_false, if_true]
  ring

theorem crossed_changed_variance_witness :
    (signal 1 1 (decode (false,false,false,false)))^2 = 4 ∧
      (signal 1 1 (decode (false,false,false,true)))^2 = 0 := by
  rw [signal_is_remaining_sign_times_known_amplitude, signal_is_remaining_sign_times_known_amplitude]
  norm_num [sign, xor]

end KAM.CrossedCueControl
