"""
DeepSSM of Massai, Zakwan, Ferrari-Trecate, used as the operator M (emme) of PerfBoostController.

The model is the DeepSSM of the `neural_ssm` library (../../SSM):

    encoder E  ->  r x SSL[ LTI core g_i  +  nonlinearity mu_i ]  ->  decoder H

With a certified core (param in {"l2ru", "zak", "l2n", "l2nt", "tv", "tvc"}), a certified
nonlinearity (ff in {"LGLU2", "BLGLU2", "MBLIP", "TLIP"}) and gamma set, the whole map has
zero-state L2-bound <= gamma (L2RU paper, Block 3). See ../l2ru_ssm.py for the paper notation.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

# Make `neural_ssm` importable from SSM/src without installing it.
_SSM_SRC = Path(__file__).resolve().parents[2] / "SSM" / "src"
if str(_SSM_SRC) not in sys.path:
    sys.path.insert(0, str(_SSM_SRC))

from neural_ssm import DeepSSM  # noqa: E402


class SSMMassai(nn.Module):
    """
    Step-by-step wrapper of neural_ssm.DeepSSM with the interface expected by PerfBoostController:
    forward(w) on one time step (batch_size, 1, dim_in) and reset().
    The recurrent state is kept between calls and not detached, so training backpropagates
    through the whole closed-loop rollout.
    """

    def __init__(self,
                 dim_in: int,
                 dim_out: int,
                 param: str = "l2ru",
                 d_model: int = 8,
                 d_state: int = 8,
                 n_layers: int = 2,
                 gamma: float = 2.0,
                 train_gamma: bool = True,
                 ff: str = "LGLU2",
                 scale: float = 1.0,
                 d_hidden: int = 4,
                 nl_layers: int = 3,
                 init: str = "eye",
                 mode: str = "loop",
                 dtype: torch.dtype = torch.float64,
                 **kwargs):
        """
        Args:
            dim_in (int):       n_u, input dimension (reconstructed disturbance w).
            dim_out (int):      n_y, output dimension (input to the plant).
            param (str):        LTI core. "l2ru" = square complete core psi_gamma (paper Block 1),
                                "zak" = diagonal core kappa_gamma (Block 2), others: "l2n", "l2nt",
                                "tv", "tvc", "lru" (the last one has no certificate).
            d_model (int):      width of the SSLs. For "l2ru" it is also the square core size n.
            d_state (int):      state size of the LTI core (ignored by "l2ru").
            n_layers (int):     number r of SSL stages.
            gamma (float):      prescribed L2-bound gamma_hat of the whole map. None -> no certificate.
            train_gamma (bool): if True, the per-core bounds gamma_i are trainable.
            ff (str):           nonlinearity mu_i (see SSM/src/neural_ssm/static_layers).
            scale (float):      initial Lipschitz bound zeta_i of mu_i.
            d_hidden (int):     hidden width of mu_i.
            nl_layers (int):    hidden layers of mu_i.
            init (str):         core initialization ("eye" or "rand" for "l2ru"/"zak").
            mode (str):         simulation mode of the recurrence ("loop" or "scan").
            dtype:              precision of the model (default float64). The "l2ru" core needs Cholesky
                                factorizations of -R (paper eq. (12), (22)); when training drives H12 close to
                                singular, the smallest eigenvalue of -R falls below float32 precision and the
                                factorization fails. Input and output keep the dtype of the caller.
            **kwargs:           any other argument of neural_ssm.DeepSSM (e.g. rmin, rmax,
                                max_phase, dropout, ssm_residual_init, ff_residual_init).
        """
        super().__init__()
        self.mode = mode
        self.model = DeepSSM(
            d_input=dim_in, d_output=dim_out,
            param=param, d_model=d_model, d_state=d_state, n_layers=n_layers,
            gamma=gamma, train_gamma=train_gamma,
            ff=ff, scale=scale, d_hidden=d_hidden, nl_layers=nl_layers,
            init=init, **kwargs,
        ).to(dtype)
        self.dtype = dtype
        self.state = None

    def forward(self, w):
        # w: (batch_size, 1, dim_in) -> (batch_size, 1, dim_out), computed in self.dtype
        y, self.state = self.model(w.to(self.dtype), state=self.state, mode=self.mode,
                                   reset_state=self.state is None)
        return y.to(w.dtype)

    def reset(self):
        self.state = None  # next call starts again from zero state

    def certified_gain_bound(self):
        """Certified L2-bound of M (only when gamma is set)."""
        return self.model.certified_gain_bound()
