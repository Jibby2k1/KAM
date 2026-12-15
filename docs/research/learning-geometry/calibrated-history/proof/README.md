# Matching a model versus predicting the token

Within one token group, call the calibrated feedback probabilities P, the projected probabilities Q and the student's probabilities R. The projection and student use two slopes on the same baseline scores x. Write a for the projected slope minus the student's slope. Then log Q − log R = a x + c with a constant c across tokens.

For an observed token j, the loss saved by using the projection instead of the student is

    log Q(j) − log R(j)
      = KL(P || R) − KL(P || Q)
        + a [x(j) − E_P x].

The first difference is nonnegative for an exact constrained projection whenever the student lies in its search interval. The second term need not be. It disappears in expectation if tokens are sampled from P. Actual tokens come from the text. Thus better imitation need not imply better prediction. The identity applies separately to every prefix and both groups. Apply it to the baseline by setting the student's slope to one.

For example, take scores (0,1), feedback slope 2 and student slope 1. The projection exactly matches feedback, yet the student assigns the low-score token probability 0.269 instead of 0.119. When that token occurs, the student wins by 0.814 nats. When the other occurs, the projection wins by 0.186.

[Lean](Alignment.lean) verifies the expected and observed identities, the exact reversal condition and zero mean under P, assuming normalized P and an affine log ratio. Application to KL uses positive probabilities on the selected support. The statements do not certify the numerical solver or distributional assumptions. [Audit](Alignment.log).
