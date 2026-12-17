import torch
import torch.nn as nn
from assistive_functions import to_tensor


# ---------- SYSTEM ----------
class LTISystem(nn.Module):
    """
    Discrete-time LTI system  x_t = A x_{t-1} + B u_{t-1} + w_t,  y_t = C x_t,  with the same interface as
    plants/robots/robots_sys.py: signals are row vectors of shape (batch_size, 1, dim), the rollout starts from x_init
    and the first disturbance sample w_0 is added to it (initial condition).
    """
    def __init__(self, A, B, C=None, x_init=None, u_init=None):
        super().__init__()
        A, B = to_tensor(A), to_tensor(B)
        self.state_dim, self.in_dim = B.shape
        assert A.shape == (self.state_dim, self.state_dim) and B.shape == (self.state_dim, self.in_dim)
        C = torch.eye(self.state_dim, dtype=A.dtype) if C is None else to_tensor(C)
        assert C.shape[1] == self.state_dim
        self.out_dim = C.shape[0]
        x_init = torch.zeros(1, self.state_dim, dtype=A.dtype) if x_init is None else to_tensor(x_init).reshape(1, -1)
        u_init = torch.zeros(1, self.in_dim, dtype=A.dtype) if u_init is None else to_tensor(u_init).reshape(1, -1)
        assert x_init.shape == (1, self.state_dim) and u_init.shape == (1, self.in_dim)
        self.register_buffer('A', A)
        self.register_buffer('B', B)
        self.register_buffer('C', C)
        self.register_buffer('x_init', x_init)
        self.register_buffer('u_init', u_init)

    def noiseless_forward(self, t, x: torch.Tensor, u: torch.Tensor):
        """
        Next state without process noise, A x + B u (row vectors: x A^T + u B^T).

        Args:
            - t: time (unused, the system is time invariant).
            - x: state, shape (batch_size, 1, state_dim) or (1, state_dim).
            - u: input, shape (batch_size, 1, in_dim) or (1, in_dim).
        Return:
            next state, shape (batch_size, 1, state_dim).
        """
        x = x.view(-1, 1, self.state_dim)
        u = u.view(-1, 1, self.in_dim)
        return x @ self.A.T + u @ self.B.T

    def forward(self, t, x, u, w):
        """Next state with the process noise w, shape (batch_size, 1, state_dim)."""
        return self.noiseless_forward(t, x, u) + w.view(-1, 1, self.state_dim)

    # simulation
    def rollout(self, controller, data, train=False):
        """
        Closed-loop rollout with a state-feedback controller (called as u_t = controller(x_t)).

        Args:
            - controller: controller with forward(x) and reset().
            - data: disturbance samples, shape (batch_size, T, state_dim); data[:, 0] is the initial condition.
            - train: if False, the logs are detached.
        Return:
            - x_log (batch_size, T, state_dim), y_log (batch_size, T, out_dim), u_log (batch_size, T, in_dim)
        """
        controller.reset()
        x = self.x_init.detach().clone().repeat(data.shape[0], 1, 1)
        u = self.u_init.detach().clone().repeat(data.shape[0], 1, 1)
        x_list, u_list = [], []
        for t in range(data.shape[1]):
            x = self.forward(t=t, x=x, u=u, w=data[:, t:t+1, :])    # shape = (batch_size, 1, state_dim)
            u = controller(x)                                       # shape = (batch_size, 1, in_dim)
            x_list.append(x)
            u_list.append(u)
        controller.reset()
        x_log, u_log = torch.cat(x_list, 1), torch.cat(u_list, 1)
        y_log = x_log @ self.C.T
        if not train:
            x_log, y_log, u_log = x_log.detach(), y_log.detach(), u_log.detach()
        return x_log, y_log, u_log
