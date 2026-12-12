"""Binary log loss and damped Newton calibration with a logistic offset."""
import numpy as np

STRENGTHS=(0., .25, .5, .75, 1.)
RIDGE=2e-4

def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def nll(z, label):
    return np.logaddexp(0, np.where(label, -z, z))


def fit(z, x, y):
    """Damped Newton with an exact penalized objective and converged gradient."""
    beta = np.zeros(x.shape[1])
    ridge = RIDGE * np.eye(len(beta))

    def objective(logits, coef):
        return np.mean(np.logaddexp(0, logits) - y * logits) + RIDGE / 2 * np.dot(coef, coef)

    for _ in range(60):
        logits = z + x @ beta
        prob = sigmoid(logits)
        gradient = x.T @ (prob - y) / len(y) + RIDGE * beta
        if np.max(np.abs(gradient)) <= 1e-10:
            return beta
        hessian = (x.T * (prob * (1 - prob))) @ x / len(y) + ridge
        direction = np.linalg.solve(hessian, gradient)
        start = objective(logits, beta)
        projected = x @ direction
        for j in range(25):
            length = .5 ** j
            proposal = beta - length * direction
            if objective(logits - length * projected, proposal) <= start + 1e-14:
                beta = proposal
                break
        else:
            raise RuntimeError("Newton line search failed")
    raise RuntimeError("Newton did not converge")
