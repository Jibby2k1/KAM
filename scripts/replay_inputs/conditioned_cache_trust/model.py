"""Two fixed experts, with a learned causal transition between their trust states."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

RATE_FLOOR = .02
RATE_SPAN = .68
DEST_FLOOR = .02
DEST_SPAN = .96
RHO_SPAN = 1.8
INITIAL = 2 / 7
INITIAL_ODDS = logit(INITIAL)
RATE_OFFSET = logit((.14 - RATE_FLOOR) / RATE_SPAN)
DEST_OFFSET = logit((INITIAL - DEST_FLOOR) / DEST_SPAN)
RHO_OFFSET = logit(.86 / RHO_SPAN)
RIDGE = .0001
ARMS = ("constant", "conditioned", "recurrent")


def evaluate(theta, x, base, heavy, arm, gradient=False, initial=INITIAL):
    """At column t the state sees emissions through t-1 and features through t."""
    n, width, d = x.shape
    parameters = x @ theta.reshape(2, d).T
    choices = expit(parameters + ([RATE_OFFSET, DEST_OFFSET] if arm != "recurrent" else [0, RHO_OFFSET]))
    scale = ((RATE_FLOOR + RATE_SPAN * choices[..., 0], DEST_FLOOR + DEST_SPAN * choices[..., 1])
             if arm != "recurrent" else (parameters[..., 0], RHO_SPAN * choices[..., 1]))
    first, second = scale
    log_ratio = np.log(heavy / base)
    s = np.empty_like(base)
    s[:, 0] = logit(initial)
    moved = np.empty_like(base)
    for t in range(1, width):
        evidence = s[:, t-1] + log_ratio[:, t-1]
        if arm == "recurrent":
            moved[:, t] = evidence - INITIAL_ODDS
            s[:, t] = INITIAL_ODDS + first[:, t] + second[:, t] * moved[:, t]
        else:
            q = expit(evidence)
            moved[:, t] = q
            probability = (1-first[:, t])*q+first[:, t]*second[:, t]
            s[:, t] = logit(probability)
    trust = expit(s)
    losses = -(np.log(base) + np.logaddexp(0, s + log_ratio) - np.logaddexp(0, s))
    if not gradient:
        return losses, s, scale
    direct = trust - expit(s + log_ratio)
    carry = direct[:, -1].copy()
    grad = np.zeros_like(parameters)
    for t in range(width-1, 0, -1):
        if arm == "recurrent":
            grad[:, t, 0] = carry
            grad[:, t, 1] = carry * moved[:, t] * second[:, t] * (1-choices[:, t, 1])
            carry = direct[:, t-1] + carry * second[:, t]
        else:
            p, q = trust[:, t], moved[:, t]
            back = carry / (p * (1-p))
            c, v = choices[:, t].T
            grad[:, t, 0] = back * (second[:, t]-q) * RATE_SPAN * c * (1-c)
            grad[:, t, 1] = back * first[:, t] * DEST_SPAN * v * (1-v)
            carry = direct[:, t-1] + back * (1-first[:, t]) * q * (1-q)
    slope = grad.reshape(-1, 2).T @ x.reshape(-1, d) / (n * width)
    return float(losses.mean()), slope.ravel()


def fit(x, base, heavy, arm):
    def objective(w):
        loss, grad = evaluate(w, x, base, heavy, arm, True)
        return loss + RIDGE * (w @ w), grad + (2 * RIDGE) * w

    size = 2*x.shape[-1]
    sweep = .15 * np.sin(1 + np.arange(size))
    attempts = []
    for start in (np.zeros(size), sweep, -sweep):
        history = [list(map(float, (objective(start)[0], np.linalg.norm(objective(start)[1], np.inf))))]
        def record(w):
            loss, grad = objective(w)
            history.append([float(loss), float(np.linalg.norm(grad, np.inf))])
        chosen = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=[(-6., 6.)]*size,
                          callback=record, options={"maxiter":150,"ftol":1e-13,"gtol":2e-7,"maxls":40})
        grad = objective(chosen.x)[1]
        projected = np.where(((chosen.x<=-6+1e-10)&(grad>0))|((chosen.x>=6-1e-10)&(grad<0)),0.,grad)
        if not chosen.success or np.linalg.norm(projected,np.inf)>5e-6:
            raise ValueError(f"unconverged {arm}: {chosen.message}, {np.linalg.norm(projected,np.inf)}")
        attempts.append({"parameters":chosen.x.tolist(),"objective":float(chosen.fun),
                         "projected_gradient":float(np.linalg.norm(projected,np.inf)),
                         "iterations":int(chosen.nit),"trace":history})
    result = min(range(len(attempts)), key=lambda i:attempts[i]["objective"])
    return {"selected_attempt":result,"attempts":attempts,"parameters":attempts[result]["parameters"]}


def gradient_audit():
    """Compare the explicit reverse scan with a separate autodiff recurrence."""
    import torch
    rng = np.random.default_rng(74946)
    x = rng.random((5,19,4))
    x[...,0] = 1
    base,heavy = np.exp(rng.uniform(-12,0,(2,5,19)))
    l,h,xt = (torch.tensor(v) for v in (base,heavy,x))
    reports = {}
    for arm in ("conditioned","recurrent"):
        errors=[]
        for w in (np.zeros(8),rng.normal(0,1,8),rng.normal(0,3,8)):
            weights = torch.tensor(w, requires_grad=True)
            pars = xt @ weights.reshape(2,4).T
            state = torch.full_like(l[:,0], INITIAL)
            recurrent_logit=torch.full_like(l[:,0], INITIAL_ODDS)
            losses=[]
            for t in range(19):
                if arm=="recurrent":
                    logits=torch.stack((-torch.nn.functional.softplus(recurrent_logit),
                                        -torch.nn.functional.softplus(-recurrent_logit)))
                    emissions=torch.stack((l[:,t].log(),h[:,t].log()))
                    losses.append(-torch.logsumexp(logits+emissions,dim=0))
                else:
                    pred = (1-state)*l[:,t] + state*h[:,t]
                    losses.append(-pred.log())
                    q = state*h[:,t]/pred
                if t+1 == 19:
                    break
                u,v = pars[:,t+1].T
                if arm=="recurrent":
                    factor = RHO_SPAN*torch.sigmoid(v+RHO_OFFSET)
                    centered = recurrent_logit + h[:,t].log() - l[:,t].log() - INITIAL_ODDS
                    recurrent_logit = INITIAL_ODDS + u + factor * centered
                else:
                    rate = RATE_FLOOR+RATE_SPAN*torch.sigmoid(u+RATE_OFFSET)
                    dest = DEST_FLOOR+DEST_SPAN*torch.sigmoid(v+DEST_OFFSET)
                    state = (1-rate)*q+rate*dest
            loss = torch.stack(losses).mean()
            loss.backward()
            explicit,grad = evaluate(w,x,base,heavy,arm,True)
            if arm=="recurrent" and not np.all(np.isfinite(weights.grad.numpy())):
                raise ValueError("nonfinite autodiff gradient")
            errors.append(max(abs(explicit-loss.item()),np.max(np.abs(grad-weights.grad.numpy()))))
        if max(errors)>1e-10:
            raise ValueError(f"gradient audit failed for {arm}: {errors}")
        reports[arm]=errors
    return reports
