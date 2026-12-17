"""
L2RU state-space model built with the `neural_ssm` library (../SSM).

Notation follows the L2RU paper:
    L. Massai, M. Zakwan, G. Ferrari-Trecate,
    "L2RU: a Structured State Space Model with prescribed L2-bound" (arXiv:2503.23818).

Architecture (paper, Fig. 1 and eq. (7)):

    encoder:  y_0 = E u                                   E in R^{n x n_u}
    SSLs:     y_i = SSL_i(y_{i-1}),       i = 1, ..., r   (cascade of r stages)
    decoder:  y   = H y_r                                 H in R^{n_y x n}

Each stage SSL_i contains a square L2-bounded LTI system g_i = (A_i, B_i, C_i, D_i)
(eq. (4), with n_h = n_d = n_z = n) parametrized by the complete map psi_gamma of
Block 1, and a Lipschitz-bounded nonlinearity mu_{nu_i, zeta_i} (eq. (5)).

Note: the library implements each stage with two gated residual branches,
    x1 = x  + a_ssm * g_i(x)
    y  = x1 + a_ff  * mu_i(x1),          a_ssm, a_ff in (0, 1),
instead of the single branch y_i = mu_i(g_i(y_{i-1})) + y_{i-1} of eq. (7).
The certificate is adapted accordingly: the factor (gamma_i * zeta_i + 1) of
eq. (40) becomes (1 + a_ssm * gamma_i) * (1 + a_ff * zeta_i).

Run with the SSM environment:
    ../SSM/.venv/bin/python l2ru_ssm.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

# Make `neural_ssm` importable from ../SSM/src without installing it.
_SSM_SRC = Path(__file__).resolve().parent.parent / "SSM" / "src"
if str(_SSM_SRC) not in sys.path:
    sys.path.insert(0, str(_SSM_SRC))

from neural_ssm import DeepSSM, SSMConfig  # noqa: E402


# ============================================================================
# TUNABLE PARAMETERS  (paper symbol -> library argument)
# ============================================================================

# ---- Dimensions (Sec. III-A, eqs. (4), (6), (7)) ---------------------------
N_U = 1            # n_u : dimension of the external input u_k.
                   #       Encoder E in R^{n x n_u}.            -> DeepSSM(d_input=...)
N_Y = 1            # n_y : dimension of the external output y_k.
                   #       Decoder H in R^{n_y x n}.            -> DeepSSM(d_output=...)
N_STATE = 8        # n   : size of the SQUARE LTI core, n_h = n_d = n_z = n (Sec. III-C).
                   #       State h_k, input d_k and output z_k of every g_i all live in R^n.
                   #       A_i is n x n, so the state matrix is square by construction.
                   #       -> DeepSSM(d_model=...). (For param="l2ru" the library uses
                   #          d_model as the state size; d_state is ignored.)
R_STAGES = 2       # r   : number of state-space layers (SSLs) in the cascade, eq. (6)-(7).
                   #                                            -> DeepSSM(n_layers=...)

# ---- L2 certificate (Def. 1, eq. (8), Block 3, Remark 3) -------------------
GAMMA_HAT = 2.0    # gamma_hat : prescribed L2-bound of the whole map f_theta, eq. (8).
                   #       Enforced by attenuating the decoder H, eq. (40).
                   #       None -> no global certificate.       -> DeepSSM(gamma=...)
TRAIN_GAMMA_I = True
                   # gamma_i = |gamma_tilde_i| (eq. (36)): L2-bound of each LTI core g_i.
                   #       True  -> gamma_tilde_i is a free (trainable) parameter (Remark 3).
                   #       False -> gamma_i fixed at its initial value.
                   #                                            -> DeepSSM(train_gamma=...)

# ---- Square core psi_gamma: initialization (Block 1, Prop. 2) --------------
INIT = "eye"       # Initial free parameters omega_0 of psi_gamma.
                   #   "eye":  X11 = X22 = EYE_SCALE * I, X21 = 0.1 * I, C~ = I, D~ = I,
                   #           close to omega_0 of eq. (23) (long-memory initialization).
                   #   "rand": X11, X21, X22 ~ RAND_SCALE * N(0, 1).
                   #                                            -> DeepSSM(init=...)
EYE_SCALE = 0.01   # scale of X11, X22 for INIT="eye".          -> SSMConfig(l2ru_eye_scale=...)
RAND_SCALE = 1.0   # scale of X11, X21, X22 for INIT="rand".    -> SSMConfig(l2ru_rand_scale=...)
ALPHA_INIT = 4.1   # alpha : free scalar in beta = gamma^2 sigma(alpha) / ||Z||_2, eq. (19).
                   #       At omega_0, every pole of A_0 has modulus
                   #       r_0 = sqrt(2 sigma(alpha) / (3 - sigma(alpha))), eqs. (24), (48).
                   #       alpha = 4.1 -> r_0 ~ 0.99 (long memory). Library default: 4.1.
EPSILON = 0.0      # epsilon : regularizer e^epsilon * I in Z and H11, eqs. (18), (20).
                   #       Prop. 2 is exact in the limit epsilon -> -inf.
                   #       Fixed buffer in the library (not trained). Library default: 0.0.
                   #       The library adds 1e-6 * I before the Cholesky factorizations,
                   #       so very negative values are numerically safe.

# ---- Lipschitz nonlinearity mu_{nu_i, zeta_i} (eqs. (5), (36), (38)) -------
FF_TYPE = "LGLU2"  # family of mu_i. Certified options: "LGLU2", "BLGLU2", "MBLIP", "TLIP"
                   #       (see SSM/src/neural_ssm/static_layers/lipschitz_mlps.py).
                   #                                            -> DeepSSM(ff=...)
ZETA_INIT = 1.0    # zeta_i : Lipschitz bound of mu_i (initial value, eq. (36)).
                   #                                            -> DeepSSM(scale=...)
TRAIN_ZETA_I = None
                   # zeta_tilde_i trainable? None -> frozen iff gamma_i is fixed.
                   #                                            -> DeepSSM(train_ff_lip=...)
D_HIDDEN = 4       # hidden width of mu_i (nu_i).               -> DeepSSM(d_hidden=...)
NL_LAYERS = 3      # hidden layers of mu_i (nu_i).              -> DeepSSM(nl_layers=...)

# ---- Library extras, not in the paper ---------------------------------------
SSM_RESIDUAL_INIT = -1.0  # logit of a_ssm (gate of the LTI branch). sigmoid(-1) ~ 0.27.
FF_RESIDUAL_INIT = -1.0   # logit of a_ff  (gate of the mu branch).
DROPOUT = 0.0             # dropout on both branches.
LEARN_X0 = False          # learned initial state. Must stay False with GAMMA_HAT: the paper
                          # certificate assumes h_0 = 0 (Sec. II, after Def. 1).

# ---- Simulation --------------------------------------------------------------
MODE = "loop"      # A from psi_gamma is dense, so the paper simulates it recursively
                   # (Sec. IV-B). "scan" also works but costs O(n^3 log T).
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# MODEL
# ============================================================================

def build_l2ru_ssm(n_u=None, n_y=None, n_state=None, r_stages=None, gamma_hat=None) -> DeepSSM:
    """Build the psi_gamma-L2RU of Block 3 with the parameters above.

    Any argument left to None takes the value of the constant at the top of the file.
    """
    n_u = N_U if n_u is None else n_u
    n_y = N_Y if n_y is None else n_y
    n_state = N_STATE if n_state is None else n_state
    r_stages = R_STAGES if r_stages is None else r_stages
    gamma_hat = GAMMA_HAT if gamma_hat is None else gamma_hat

    torch.manual_seed(SEED)
    config = SSMConfig(
        d_model=n_state,
        n_layers=r_stages,
        param="l2ru",
        gamma=gamma_hat,
        train_gamma=TRAIN_GAMMA_I,
        init=INIT,
        l2ru_eye_scale=EYE_SCALE,
        l2ru_rand_scale=RAND_SCALE,
        ff=FF_TYPE,
        scale=ZETA_INIT,
        train_ff_lip=TRAIN_ZETA_I,
        d_hidden=D_HIDDEN,
        nl_layers=NL_LAYERS,
        dropout=DROPOUT,
        learn_x0=LEARN_X0,
        ssm_residual_init=SSM_RESIDUAL_INIT,
        ff_residual_init=FF_RESIDUAL_INIT,
    )
    model = DeepSSM(d_input=n_u, d_output=n_y, config=config)
    # alpha and epsilon are hard-coded in the L2RU cell, so set them after construction.
    with torch.no_grad():
        for block in model.blocks:
            block.lru.alpha.fill_(ALPHA_INIT)
            block.lru.epsilon.fill_(EPSILON)
    return model.to(DEVICE)


class L2RUOperator(torch.nn.Module):
    """L2RU used as the operator M of PerfBoostController (controllers/PB_controller.py).

    The controller calls M one time step at a time, so the recurrent state is kept
    between calls (and not detached, so training backpropagates through the rollout).
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.model = build_l2ru_ssm(**kwargs)
        self.state = None

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        # w: (batch, 1, n_u) -> (batch, 1, n_y)
        y, self.state = self.model(w, state=self.state, mode=MODE, reset_state=self.state is None)
        return y

    def reset(self):
        self.state = None  # next call starts again from h_0 = 0


# Paper name of each free parameter of one psi_gamma core (Block 1).
CORE_PARAM_NAMES = {
    "alpha": "alpha       (eq. 19, pole modulus at init)",
    "gamma": "gamma_i     (eq. 36, L2-bound of g_i)",
    "X11_params": "X11         (eq. 20, lower-triangular)",
    "X22_params": "X22         (eq. 18, lower-triangular)",
    "Skew_params": "S           (eq. 17, skew-symmetric -> Q orthogonal)",
    "X21": "X21         (eqs. 18, 21)",
    "C": "C~          (eq. 14)",
    "Dt": "D~          (eqs. 15, 18, 21)",
}


def lti_matrices(model: DeepSSM) -> list[dict[str, torch.Tensor]]:
    """(A_i, B_i, C_i, D_i, gamma_i) = psi_gamma(omega_i) for each stage, eq. (37)."""
    out = []
    with torch.no_grad():
        for block in model.blocks:
            A, B, C, D = block.lru._compute_ssm()
            out.append({"A": A, "B": B, "C": C, "D": D, "gamma": block.lru.gamma.abs()})
    return out


def hinf_norm(A, B, C, D, n_freq: int = 2048) -> float:
    """Discrete-time H-infinity norm on a frequency grid = L2-gain of an LTI system."""
    A, B, C, D = (M.detach().double().cpu() for M in (A, B, C, D))
    n = A.shape[0]
    best = 0.0
    for w in torch.linspace(0, math.pi, n_freq, dtype=torch.float64):
        z = torch.exp(1j * w)
        G = C.to(torch.complex128) @ torch.linalg.solve(
            z * torch.eye(n, dtype=torch.complex128) - A.to(torch.complex128),
            B.to(torch.complex128),
        ) + D.to(torch.complex128)
        best = max(best, torch.linalg.matrix_norm(G, 2).item())
    return best


def describe(model: DeepSSM) -> None:
    n, r = N_STATE, R_STAGES
    print(f"psi_gamma-L2RU: n_u={N_U}, n_y={N_Y}, n={n}, r={r}, gamma_hat={GAMMA_HAT}")
    print(f"device={DEVICE}, mode={MODE}")

    print("\nFree parameters of stage 1 (Block 1):")
    core = model.blocks[0].lru
    n_core = 0
    for name, p in core.named_parameters():
        n_core += p.numel()
        print(f"  {CORE_PARAM_NAMES.get(name, name):55s} shape={tuple(p.shape)}")
    print(f"  per-core count = {n_core}  (paper Tab. 1: (9n^2+n)/2 + 2 = {(9 * n * n + n) // 2 + 2})")

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal trainable parameters (cores + mu_i + gates + E, H): {total}")

    print("\nLTI cores (A_i must be Schur, ||g_i||_inf <= gamma_i):")
    for i, m in enumerate(lti_matrices(model), start=1):
        rho = torch.linalg.eigvals(m["A"]).abs().max().item()
        print(f"  stage {i}: A {tuple(m['A'].shape)}, spectral radius = {rho:.4f}, "
              f"gamma_i = {m['gamma'].item():.4f}, H_inf = {hinf_norm(**{k: m[k] for k in 'ABCD'}):.4f}")

    if GAMMA_HAT is not None:
        print(f"\nCertified bound of the full map: {model.certified_gain_bound().item():.4f}"
              f" <= gamma_hat = {GAMMA_HAT}")


if __name__ == "__main__":
    model = build_l2ru_ssm()
    describe(model)

    u = torch.randn(4, 200, N_U, device=DEVICE)  # (batch, time, n_u)
    y, states = model(u, mode=MODE)
    print(f"\nForward pass: u {tuple(u.shape)} -> y {tuple(y.shape)}")
