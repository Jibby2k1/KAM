import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Gauge
variable {E F : Type} [AddCommGroup E] [AddCommGroup F]
variable (V : E →+ F) (W : F →+ E) (φ : F → F) (q : E) (b μ : F)
def native := q + W (φ (V q + b))
def centered := q + W (φ (V q + b) - μ)
def reflected := q + W (μ + μ - φ (V q + b))
theorem toNative :
    centered V W φ q b μ = native V W φ (q - W μ) (b + V (W μ)) := by
  unfold centered native
  rw [map_sub, map_sub, show V q - V (W μ) + (b + V (W μ)) = V q + b by abel]
  abel
theorem toCentered :
    native V W φ q b = centered V W φ (q + W μ) (b - V (W μ)) μ := by
  unfold centered native
  rw [map_sub, map_add, show V q + V (W μ) + (b - V (W μ)) = V q + b by abel]
  abel
theorem mirror :
    reflected V W φ q b μ =
    native V (-W) φ (q + W (μ + μ)) (b - V (W (μ + μ))) := by
  unfold reflected native
  rw [map_sub, map_add V, show V q + V (W (μ + μ)) + (b - V (W (μ + μ))) = V q + b by abel]
  change q + (W (μ+μ) - W (φ (V q + b))) = q + W (μ+μ) + -(W (φ (V q + b)))
  abel
theorem removal :
    (centered V W φ q b μ - q) -
    (native V W φ (q - W μ) (b + V (W μ)) - (q - W μ)) = -(W μ) := by
  rw [toNative]
  abel
theorem anchored (r : E) :
    centered V W φ q b μ - centered V W φ r b μ =
    native V W φ q b - native V W φ r b := by
  unfold centered native
  rw [map_sub, map_sub]
  abel
end Gauge
#print axioms Gauge.toNative
#print axioms Gauge.toCentered
#print axioms Gauge.mirror
#print axioms Gauge.removal
#print axioms Gauge.anchored
