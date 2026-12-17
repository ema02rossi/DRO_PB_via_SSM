import torch
import torch.nn as nn


class LinearFeedbackController(nn.Module):
    """
    Static linear state-feedback controller u_t = K x_meas_t for a linear system, where x_meas is the measured state.

    Signals are row vectors, as in the plants of this repository: x_meas has shape (..., dim_in), e.g.
    (batch, 1, state_dim), and the controller returns u = x_meas @ K with shape (..., dim_out). The default gain stacks
    an identity of size dim_out on top of a block of zeros,
        K = [ I_{dim_out} ; 0_{(dim_in - dim_out) x dim_out} ],   shape (dim_in, dim_out),
    so that u is made of the first dim_out components of the measured state.
    """

    def __init__(self, dim_in: int, dim_out: int, K: torch.Tensor = None, train_K: bool = False):
        """
        Args:
            - dim_in: dimension of the measured state x_meas (dim_in >= dim_out for the default K).
            - dim_out: dimension of the control input.
            - K: optional gain of shape (dim_in, dim_out); default [I; 0].
            - train_K: if True, K is a trainable parameter, otherwise a fixed buffer.
        """
        super().__init__()
        assert dim_in > 0 and dim_out > 0
        self.dim_in, self.dim_out = dim_in, dim_out
        if K is None:
            assert dim_in >= dim_out, "the default gain [I; 0] needs dim_in >= dim_out"
            K = torch.cat((torch.eye(dim_out), torch.zeros(dim_in - dim_out, dim_out)), dim=0)
        K = torch.as_tensor(K, dtype=torch.get_default_dtype())
        assert K.shape == (dim_in, dim_out), "K must have shape (dim_in, dim_out) = (%i, %i)" % (dim_in, dim_out)
        if train_K:
            self.K = nn.Parameter(K)
        else:
            self.register_buffer("K", K)

    def forward(self, x_meas: torch.Tensor) -> torch.Tensor:
        """
        Args:
            - x_meas: measured state, shape (..., dim_in), with at least one element.
        Return:
            - control input u = x_meas @ K, shape (..., dim_out).
        """
        assert x_meas.dim() >= 1 and x_meas.numel() >= 1, "the measured state must be a non-empty tensor"
        assert x_meas.shape[-1] == self.dim_in, "the last dimension of the measured state must be dim_in = %i" % self.dim_in
        return x_meas @ self.K

    def reset(self):
        """The controller has no internal state (kept for compatibility with the rollouts of the plants)."""
        pass


class CausalLinearFeedbackController(nn.Module):
    """
    Causal, time-varying linear state feedback with memory over a horizon T:
        u_t = sum_{s=0}^{t} K_{t,s} x_s,       t = 0, ..., T-1,
    i.e. u = K x with the block lower-triangular matrix
        K = [ K_{0,0}     0        ...  0
              K_{1,0}   K_{1,1}    ...  0
              ...
              K_{T-1,0} K_{T-1,1}  ...  K_{T-1,T-1} ],   blocks K_{t,s} of shape (dim_out, dim_in).

    Implementation: a memory vector of T*dim_in zeros; when x_t is measured it is written in the positions
    dim_in*t, ..., dim_in*(t+1) - 1, and u_t is the block row t of K times the memory vector. The entries of future
    states are still zero, and a block lower-triangular mask sets K_{t,s} = 0 for s > t, so the controller is causal
    for every value of the parameters (dim_in * dim_out * T (T + 1) / 2 effective parameters).
    """

    def __init__(self, dim_in: int, dim_out: int, horizon: int, K: torch.Tensor = None):
        """
        Args:
            - dim_in: dimension n of the measured state.
            - dim_out: dimension m of the control input.
            - horizon: number T of time steps (the controller is defined for t = 0, ..., T-1).
            - K: optional initial gain of shape (T*m, T*n); default zero (open loop). Only its block lower-triangular
                 part is used.
        """
        super().__init__()
        assert dim_in > 0 and dim_out > 0 and horizon > 0
        self.dim_in, self.dim_out, self.horizon = dim_in, dim_out, horizon
        n, m, T = dim_in, dim_out, horizon
        K = torch.zeros(T * m, T * n) if K is None else torch.as_tensor(K, dtype=torch.get_default_dtype())
        assert K.shape == (T * m, T * n), "K must have shape (T*dim_out, T*dim_in) = (%i, %i)" % (T * m, T * n)
        self.K = nn.Parameter(K.clone())
        # block lower-triangular mask: block (t, s) is kept only for s <= t
        self.register_buffer("mask", torch.kron(torch.tril(torch.ones(T, T)), torch.ones(m, n)))
        self.reset()

    @property
    def K_causal(self) -> torch.Tensor:
        """Effective gain: K with the blocks above the block diagonal set to zero."""
        return self.K * self.mask

    def reset(self):
        """Start of a new trajectory: time t = 0 and empty memory (allocated at the first measurement)."""
        self.t = 0
        self.memory = None

    def forward(self, x_meas: torch.Tensor) -> torch.Tensor:
        """
        Args:
            - x_meas: measured state at the current time t, shape (batch, 1, dim_in) or (batch, dim_in).
        Return:
            - control input u_t, shape (batch, 1, dim_out).
        """
        n, m, t = self.dim_in, self.dim_out, self.t
        assert t < self.horizon, "the controller is defined only for t < horizon = %i" % self.horizon
        x = x_meas.reshape(x_meas.shape[0], n)
        if self.memory is None:
            self.memory = torch.zeros(x.shape[0], self.horizon * n, dtype=x.dtype, device=x.device)
        # write x_t in positions n*t, ..., n*(t+1) - 1 (on a copy: the previous memory is part of the autograd graph)
        memory = self.memory.clone()
        memory[:, n * t:n * (t + 1)] = x
        self.memory = memory
        # u_t = block row t of K times the memory vector
        u = memory @ self.K_causal[m * t:m * (t + 1), :].T                      # shape = (batch, dim_out)
        self.t += 1
        return u.reshape(-1, 1, m)

    def gain_block(self, t: int, s: int) -> torch.Tensor:
        """Block K_{t,s} of shape (dim_out, dim_in) (zero for s > t)."""
        n, m = self.dim_in, self.dim_out
        return self.K_causal[m * t:m * (t + 1), n * s:n * (s + 1)]
