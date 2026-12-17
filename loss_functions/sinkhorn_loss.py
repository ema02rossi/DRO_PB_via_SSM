"""
Sinkhorn DRO loss of
    J. Wang, R. Gao, Y. Xie, "Sinkhorn Distributionally Robust Optimization" (arXiv:2109.11926),
eq. (14), with a fixed Lagrange multiplier lambda (soft Sinkhorn constraint, end of Sec. 4.1.2):

    F^L(theta) = E_{x ~ P_hat} E_{z_1..z_m ~ Q_{x,eps}} [ lam*eps * log( 1/m * sum_j exp( f_theta(z_j) / (lam*eps) ) ) ],
    m = 2^L.

Here
    x            a disturbance sequence w of shape (T, state_dim) from the training data (P_hat),
    f_theta(z)   closed-loop cost of one rollout of the controller theta with disturbance z,
    Q_{x,eps}    kernel distribution of eq. (3), dQ(z) ∝ exp(-c(x,z)/eps) dnu(z), for the transport cost
                 c(x, z) = 1/2 ||x - z||^2. It is Gaussian for both reference measures nu (`reference`):
                   "lebesgue":  nu = Lebesgue            ->  Q_{x,eps} = N(x, eps I)   (Remark 8)
                   "gaussian":  nu = N(0, I) (standard)  ->  Q_{x,eps} = N( x / (1 + eps), eps / (1 + eps) I )
                 (product of two Gaussian densities).
                 For the future lambda search, rho_bar of eq. (2) also depends on nu:
                   lebesgue:  rho_bar = rho + eps d/2 log(2 pi eps)
                   gaussian:  rho_bar = rho + eps d/2 log(eps / (1 + eps)) - eps E_x ||x||^2 / (2 (1 + eps))

lam*eps -> +inf gives the plain average of f (SAA, standard training);
lam*eps -> 0    gives the worst case among the m perturbed samples.

Two gradient estimators of grad F^L (Sec. 4.1.1), selected with `estimator`:
    "SG"       eq. (15): gradient of U_{1:2^L} with 2^L samples per x.
    "RT-MLMC"  eqs. (16)-(17): random level l ~ p_l = 2^-l / (2 - 2^-L), l = 0..L, 2^l samples per x,
               gradient of A_l / p_l with
                   A_l = U_{1:2^l} - 1/2 U_{1:2^(l-1)} - 1/2 U_{2^(l-1)+1:2^l},   A_0 = U_{1:1}.
               Unbiased for grad F^L, with on average (L+1)/(2-2^-L) samples per x instead of 2^L.
where U_{n1:n2} = lam*eps * log( mean_{j in [n1:n2]} exp(f_theta(z_j)/(lam*eps)) ).
"""

import math
import torch


class SinkhornDROLoss:
    def __init__(self, base_loss, lam: float, eps: float, level: int = 2, estimator: str = "SG",
                 reference: str = "lebesgue"):
        """
        Args:
            base_loss: nominal loss f, called as base_loss(xs, us, reduction="none") -> shape (S,).
            lam (float): fixed Lagrange multiplier lambda > 0.
            eps (float): entropic regularization epsilon > 0.
            level (int): maximum level L in eq. (14); at most 2^L perturbed samples z_j per x.
            estimator (str): gradient estimator, "SG" (eq. (15)) or "RT-MLMC" (eq. (17)).
            reference (str): reference measure nu of the Sinkhorn distance, "lebesgue" or "gaussian" (= N(0, I)).
        """
        assert lam > 0 and eps > 0 and level >= 0
        assert estimator in ("SG", "RT-MLMC"), "estimator must be 'SG' or 'RT-MLMC'"
        assert reference in ("lebesgue", "gaussian"), "reference must be 'lebesgue' or 'gaussian'"
        self.base_loss = base_loss
        self.lam, self.eps = lam, eps
        self.level = level
        self.estimator = estimator
        self.reference = reference
        # truncated geometric distribution of the level, eq. (16)
        self.p_level = torch.tensor([2.0 ** -l for l in range(level + 1)]) / (2 - 2.0 ** -level)
        self._levels = None  # levels drawn by the last call to perturb() (RT-MLMC only)

    def perturb(self, data):
        """
        Sample z_j ~ Q_{x,eps} for every x in the batch (Gaussian, see the module docstring):
        2^L samples per x for "SG", 2^l with a random level l per x for "RT-MLMC".

        Args:
            - data: nominal samples x ~ P_hat, shape (S, T, state_dim).
        Return:
            - perturbed samples, shape (sum_i n_i, T, state_dim); the n_i rows of x_i are contiguous.
        """
        if self.estimator == "SG":
            counts = torch.full((data.shape[0],), 2 ** self.level)
        else:
            self._levels = torch.multinomial(self.p_level, data.shape[0], replacement=True)
            counts = 2 ** self._levels
        x = data.repeat_interleave(counts.to(data.device), dim=0)
        if self.reference == "lebesgue":
            mean, var = x, self.eps                                    # Q_{x,eps} = N(x, eps I)
        else:
            mean = x / (1 + self.eps)                                  # Q_{x,eps} = N(x/(1+eps), eps/(1+eps) I)
            var = self.eps / (1 + self.eps)
        return mean + math.sqrt(var) * torch.randn_like(x)

    def _U(self, f):
        """U = lam*eps * log(mean_j exp(f_j / (lam*eps))), computed with logsumexp to avoid overflow."""
        lam_eps = self.lam * self.eps
        return lam_eps * (torch.logsumexp(f / lam_eps, dim=-1) - math.log(f.shape[-1]))

    def forward(self, xs, us):
        """
        Loss on one batch, to be called on the rollouts driven by the output of perturb().

        Args:
            - xs, us: closed-loop rollouts, shapes (sum_i n_i, T, .).
        Return:
            - scalar loss whose gradient is the selected estimator.
              Its value is the batch estimate of F^L ("SG") or of F^l at the drawn levels ("RT-MLMC").
        """
        value, surrogate = self._value_and_surrogate(xs, us)
        if self.estimator == "SG":
            return surrogate
        # value for logging, gradient of the RT-MLMC surrogate for backward()
        return value.detach() + surrogate - surrogate.detach()

    def objective_estimate(self, xs, us):
        """
        Unbiased estimate of F^L(theta; lambda) on the rollouts driven by perturb():
        eq. (14) averaged over x for "SG", the RT-MLMC objective estimator eq. (18) for "RT-MLMC".
        """
        return self._value_and_surrogate(xs, us)[1].detach()

    def _value_and_surrogate(self, xs, us):
        """
        Return (value, surrogate):
            SG:       both = mean over x of U_{1:2^L}.
            RT-MLMC:  value = mean of U_{1:2^l} at the drawn levels (for logging),
                      surrogate = mean of A_l / p_l (eqs. (17)-(18)).
        """
        f = self.base_loss(xs, us, reduction="none")                        # f_theta(z_j), shape (sum_i n_i,)
        if self.estimator == "SG":
            U = self._U(f.reshape(-1, 2 ** self.level)).mean()              # mean over x of U_{1:2^L}
            return U, U

        # RT-MLMC: one random level per x, eq. (17), averaged over the batch
        values, surrogates = [], []
        for f_i, l in zip(torch.split(f, (2 ** self._levels).tolist()), self._levels.tolist()):
            U_full = self._U(f_i)
            if l == 0:
                A = U_full
            else:
                half = f_i.shape[0] // 2
                A = U_full - 0.5 * self._U(f_i[:half]) - 0.5 * self._U(f_i[half:])
            surrogates.append(A / self.p_level[l])
            values.append(U_full)
        return torch.stack(values).mean(), torch.stack(surrogates).mean()

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)


# ---------------------------------------------------------------------------
# Dual problem (D):  min_{lambda >= 0}  Psi(lambda) = lambda * rho_bar + min_theta F(theta; lambda)
# ---------------------------------------------------------------------------

def rho_bar(rho: float, eps: float, data, reference: str = "lebesgue") -> float:
    """
    rho_bar = rho + eps * E_{x ~ P_hat}[ log E_{z ~ nu}[ exp(-c(x, z) / eps) ] ], eq. (2), for c = 1/2 ||x - z||^2:
        lebesgue:     rho_bar = rho + eps d/2 log(2 pi eps)
        gaussian:     rho_bar = rho + eps d/2 log(eps / (1 + eps)) - eps E_x ||x||^2 / (2 (1 + eps))   (nu = N(0, I))
    with d the dimension of one sample x. The Sinkhorn DRO problem is feasible iff rho_bar >= 0 (Theorem 1).

    Args:
        - rho: radius of the Sinkhorn ball.
        - eps: entropic regularization epsilon.
        - data: nominal samples x ~ P_hat, shape (N, T, state_dim).
        - reference: reference measure nu, "lebesgue" or "gaussian".
    """
    d = data[0].numel()
    if reference == "lebesgue":
        return rho + eps * d / 2 * math.log(2 * math.pi * eps)
    mean_sq_norm = data.reshape(data.shape[0], -1).pow(2).sum(1).mean().item()
    return rho + eps * d / 2 * math.log(eps / (1 + eps)) - eps * mean_sq_norm / (2 * (1 + eps))


@torch.no_grad()
def dual_objective(loss_fn: SinkhornDROLoss, sys, controller, data, rho_bar_value: float, n_repeats: int = 10) -> float:
    """
    Estimate of the dual objective for a trained controller theta_hat (Algorithm 2, with one controller):
        Psi_hat(lambda) = lambda * rho_bar + F_hat(theta_hat; lambda),
    with F_hat averaged over n_repeats independent draws of the perturbations z_j ~ Q_{x,eps}.

    Args:
        - loss_fn: Sinkhorn loss with the multiplier lambda the controller was trained with.
        - sys: plant, with rollout(controller, data, train).
        - controller: trained controller theta_hat.
        - data: nominal samples x on which F is estimated, shape (S, T, state_dim).
    """
    F_hat = 0.0
    for _ in range(n_repeats):
        xs, _, us = sys.rollout(controller=controller, data=loss_fn.perturb(data), train=False)
        F_hat += loss_fn.objective_estimate(xs, us).item() / n_repeats
    return loss_fn.lam * rho_bar_value + F_hat


def lambda_bisection(oracle, lam_low: float, lam_up: float, max_iter: int, logger=None):
    """
    Bisection search for the optimal multiplier of (D) with an inexact objective oracle (Algorithm 3).
    Five evenly spaced points; only the three inner ones are queried, so the end points (e.g. lambda = 0)
    are never evaluated. Each iteration halves the interval with two new oracle queries.

    Args:
        - oracle: function lambda -> Psi_hat(lambda).
        - lam_low, lam_up: initial interval [lambda_l, lambda_u], assumed to contain lambda*.
        - max_iter: number T' of iterations.
    Return:
        - (approximately optimal lambda, dict {lambda: Psi_hat} of all queried points).
    """
    psi = {}

    def query(lam):
        if lam not in psi:
            psi[lam] = oracle(lam)
        return psi[lam]

    beta = [lam_low + k * (lam_up - lam_low) / 4 for k in range(5)]            # beta_1 ... beta_5
    i = min((1, 2, 3), key=lambda k: query(beta[k]))                            # argmin over beta_2, beta_3, beta_4
    for t in range(1, max_iter + 1):
        b1, b3, b5 = beta[i - 1], beta[i], beta[i + 1]                          # keep the minimum and its neighbors
        beta = [b1, (b1 + b3) / 2, b3, (b3 + b5) / 2, b5]                       # new middle-left / middle-right points
        i = min((1, 2, 3), key=lambda k: query(beta[k]))
        if logger is not None:
            logger.info('[lambda bisection] iteration %i/%i: interval [%.4g, %.4g], best lambda so far %.4g (Psi = %.4f)'
                        % (t, max_iter, beta[0], beta[4], beta[i], psi[beta[i]]))
    return beta[i], psi
