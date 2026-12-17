"""Franka FR3 pre-stabilized by the PD + gravity compensation controller of the Gazebo simulation.

Nominal model used to collect the process-noise dataset (arrival_monitor.py in franka_ros2):
joint 7 (wrist rotation, held by Coulomb friction in Gazebo) is locked at its set-point, the
state of the remaining n = 6 joints is x = (q, dq) and the closed loop with the PD + G controller
and the performance-boosting torque u is

    M(q) ddq + C(q, dq) dq + G(q) = G(q) + Kp (q_d - q) - Kv dq + u
 => ddq = M(q)^-1 (Kp (q_d - q) - Kv dq + u - C(q, dq) dq),

discretized with forward Euler (dt = 1 ms, the Gazebo physics step):

    q_{t+1}  = q_t  + dt dq_t
    dq_{t+1} = dq_t + dt ddq_t.

The performance-boosting controller can run at a lower rate than the PD: one step of the plant
(noiseless_forward) is made of `substeps` Euler steps of dt with u held constant (zero-order hold),
i.e. the PB sampling time is substeps * dt (e.g. substeps = 10: PB at 100 Hz, PD at 1 kHz).

ddq is computed with Pinocchio's ABA on a gravity-free model (G cancels exactly); its gradients
w.r.t. q, dq and u (needed to backpropagate through the rollouts) come from
pin.computeABADerivatives in a custom torch.autograd.Function.
"""

import math
import os

import numpy as np
import pinocchio as pin
import torch

HERE = os.path.dirname(os.path.abspath(__file__))

# Set-point and PD gains of pd_gravity_controller.py (gazebo_pd_gravity_controller.launch.py)
Q_DESIRED = [math.pi / 2, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4]
KP = [8.0, 40.0, 40.0, 40.0, 15.0, 15.0, 2.0]
KV = [4.0, 15.0, 12.0, 12.0, 1.3, 1.4, 0.03]


class _ClosedLoopAcceleration(torch.autograd.Function):
    """ddq(q, dq, u) of the PD closed loop for a batch of states, with analytic gradients."""

    @staticmethod
    def forward(ctx, q, dq, u, sys):
        q_np = q.detach().cpu().numpy().astype(np.float64)
        dq_np = dq.detach().cpu().numpy().astype(np.float64)
        tau = sys.kp_np * (sys.q_d_np - q_np) - sys.kv_np * dq_np + u.detach().cpu().numpy()
        ddq = np.stack([pin.aba(sys.model, sys.data, q_np[b], dq_np[b], tau[b])
                        for b in range(q_np.shape[0])])
        ctx.sys = sys
        ctx.saved = (q_np, dq_np, tau)
        return torch.as_tensor(ddq, dtype=q.dtype, device=q.device)

    @staticmethod
    def backward(ctx, grad_ddq):
        sys = ctx.sys
        q_np, dq_np, tau = ctx.saved
        g = grad_ddq.detach().cpu().numpy().astype(np.float64)
        grad_q, grad_dq, grad_u = np.zeros_like(g), np.zeros_like(g), np.zeros_like(g)
        for b in range(g.shape[0]):
            ddq_dq, ddq_ddq, minv = pin.computeABADerivatives(
                sys.model, sys.data, q_np[b], dq_np[b], tau[b])
            # chain rule through tau = Kp (q_d - q) - Kv dq + u
            grad_u[b] = g[b] @ minv
            grad_q[b] = g[b] @ ddq_dq - grad_u[b] * sys.kp_np
            grad_dq[b] = g[b] @ ddq_ddq - grad_u[b] * sys.kv_np
        as_t = lambda a: torch.as_tensor(a, dtype=grad_ddq.dtype, device=grad_ddq.device)
        return as_t(grad_q), as_t(grad_dq), as_t(grad_u), None


class FrankaSystem(torch.nn.Module):
    def __init__(self, urdf_path=None, x_init=None, u_init=None, q_desired=None, kp=None, kv=None,
                 locked_joints=('fr3_joint7',), dt=0.001, substeps=1):
        """
        Args:
            urdf_path: URDF of the FR3 without gripper. Defaults to fr3.urdf in this folder.
            x_init: initial state (q, dq) of the active joints. Defaults to xbar (equilibrium).
            u_init: initial input to the plant. Defaults to zero when None.
            q_desired: set-point of the PD controller for the 7 joints [rad].
            kp, kv: PD gains for the 7 joints.
            locked_joints: joints locked at q_desired in the nominal model.
            dt: discretization step of the PD closed loop [s].
            substeps: Euler steps of dt per step of the plant (PB sampling time = substeps * dt).
        """
        super().__init__()
        urdf_path = os.path.join(HERE, 'fr3.urdf') if urdf_path is None else urdf_path
        q_desired = np.array(Q_DESIRED if q_desired is None else q_desired, dtype=float)
        kp = np.array(KP if kp is None else kp, dtype=float)
        kv = np.array(KV if kv is None else kv, dtype=float)
        self.h = dt
        self.substeps = int(substeps)
        self.dt_pb = self.h * self.substeps   # sampling time of the PB controller [s]

        # Pinocchio model with the locked joints removed (their inertia is merged into the parent)
        full = pin.buildModelFromUrdf(urdf_path)
        joint_names = [full.names[j] for j in range(1, full.njoints)]
        q_ref = pin.neutral(full)
        for name in locked_joints:
            q_ref[full.joints[full.getJointId(name)].idx_q] = q_desired[joint_names.index(name)]
        self.model = pin.buildReducedModel(full, [full.getJointId(n) for n in locked_joints], q_ref)
        self.model.gravity.linear[:] = 0.0  # G(q) is compensated exactly by the PD controller
        self.data = self.model.createData()
        self.active_joints = [self.model.names[j] for j in range(1, self.model.njoints)]
        active = [joint_names.index(name) for name in self.active_joints]
        self.q_d_np, self.kp_np, self.kv_np = q_desired[active], kp[active], kv[active]

        # dimensions
        self.n_joints = self.model.nv
        self.state_dim = 2 * self.n_joints
        self.in_dim = self.n_joints

        # equilibrium of the PD closed loop and initial state
        xbar = torch.cat([torch.tensor(self.q_d_np), torch.zeros(self.n_joints)]).reshape(1, -1)
        self.register_buffer('xbar', xbar)  # shape = (1, state_dim)
        x_init = self.xbar.detach().clone() if x_init is None else x_init.reshape(1, -1)
        self.register_buffer('x_init', x_init)
        u_init = torch.zeros(1, self.in_dim, dtype=xbar.dtype) if u_init is None else u_init.reshape(1, -1)
        self.register_buffer('u_init', u_init)
        assert self.x_init.shape[1] == self.state_dim and self.u_init.shape[1] == self.in_dim

    def noiseless_forward(self, t, x: torch.Tensor, u: torch.Tensor):
        """
        forward of the plant without the process noise.

        Args:
            - x (torch.Tensor): plant's state at t. shape = (batch_size, 1, state_dim)
            - u (torch.Tensor): plant's input at t. shape = (batch_size, 1, in_dim)

        Returns:
            next state of the noise-free dynamics.
        """
        x = x.view(-1, self.state_dim)
        u = u.view(-1, self.in_dim).expand(x.shape[0], -1)
        q, dq = x[:, :self.n_joints], x[:, self.n_joints:]
        for _ in range(self.substeps):    # u held constant over the substeps
            ddq = _ClosedLoopAcceleration.apply(q, dq, u, self)
            q, dq = q + self.h * dq, dq + self.h * ddq
        f = torch.cat([q, dq], dim=1)
        return f.view(-1, 1, self.state_dim)    # shape = (batch_size, 1, state_dim)

    def forward(self, t, x, u, w):
        """
        forward of the plant with the process noise.

        Args:
            - x (torch.Tensor): plant's state at t. shape = (batch_size, 1, state_dim)
            - u (torch.Tensor): plant's input at t. shape = (batch_size, 1, in_dim)
            - w (torch.Tensor): process noise at t. shape = (batch_size, 1, state_dim)

        Returns:
            next state.
        """
        return self.noiseless_forward(t, x, u) + w.view(-1, 1, self.state_dim)

    # simulation
    def rollout(self, controller, data, train=False):
        """
        rollout of the closed loop for rollouts of the process noise

        Args:
            - data: sequence of disturbance samples of shape
                (batch_size, T, state_dim).

        Rerurn:
            - x_log of shape = (batch_size, T, state_dim)
            - u_log of shape = (batch_size, T, in_dim)
        """

        # init
        controller.reset()
        x = self.x_init.detach().clone().repeat(data.shape[0], 1, 1)
        u = self.u_init.detach().clone().repeat(data.shape[0], 1, 1)

        # Simulate
        for t in range(data.shape[1]):
            x = self.forward(t=t, x=x, u=u, w=data[:, t:t+1, :])    # shape = (batch_size, 1, state_dim)
            u = controller(x)                                       # shape = (batch_size, 1, in_dim)

            if t == 0:
                x_log, u_log = x, u
            else:
                x_log = torch.cat((x_log, x), 1)
                u_log = torch.cat((u_log, u), 1)

        controller.reset()
        if not train:
            x_log, u_log = x_log.detach(), u_log.detach()

        return x_log, None, u_log


def load_dataset(file_name=os.path.join(HERE, 'dataset.pt'), clean=False, xbar=None):
    """
    Loads the process-noise dataset collected in Gazebo, shape (N, T, state_dim).

    The dataset stores w_0 = x_0 = (q_0, 0); since the rollout starts from x_init = xbar and
    f(xbar, 0) = xbar, the first sample is shifted to w_0 = x_0 - xbar.
    """
    raw = torch.load(file_name)
    data = (raw['dataset_clean'] if clean else raw['dataset']).clone()
    if xbar is None:
        xbar = torch.cat([torch.tensor(Q_DESIRED[:6], dtype=data.dtype), torch.zeros(6, dtype=data.dtype)])
    data[:, 0, :] -= xbar.reshape(-1).to(data.dtype)
    return data
