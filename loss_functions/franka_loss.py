import os

import numpy as np
import torch

from . import LQLossFH
from config import BASE_DIR, device

URDF_PATH = os.path.join(BASE_DIR, 'plants', 'franka', 'fr3.urdf')


class FrankaLoss(LQLossFH):
    def __init__(
        self, xbar, q_weight=1.0, dq_weight=0.1, alpha_u=1e-3, alpha_obst=1.0,
        obstacle_center=((0.2171, 0.2171), (0.2171, -0.2171)), obstacle_radius=0.06, act_dist=0.4, barrier_delta=1e-3,
        alpha_jl=0.0, jl_margin=0.1, points_per_segment=2,
        n_joints=6, urdf_path=URDF_PATH, loss_bound=None, sat_bound=None, dtype=torch.float64
    ):
        """
        Loss of the FR3 closed loop (plants/franka/franka_sys.py), state x = (q, dq) of the
        n_joints active joints (joint 7 locked):

            1/T sum_t [ (x_t - xbar)^T Q (x_t - xbar) + u_t^T R u_t + alpha_obst sum_p B(d_p,t)
                        + alpha_jl sum_i P(q_i,t) ],
            Q = diag(q_weight I, dq_weight I),   R = alpha_u I,

        where d_p,t is the horizontal distance of the point p from the axis of a (vertical) cylinder; the
        barrier is summed over all the points and all the cylinders (same radius).
        The points lie on the segments O2-O3, ..., O6-O7 between the origins of the frames fr3_link2, ...,
        fr3_link7 of the URDF (the modified Denavit-Hartenberg frames of the FR3): each segment is split
        into points_per_segment equal parts and the points are the ends of the parts, O_i + k/n (O_{i+1} - O_i),
        k = 1, ..., n (n = 2: O3, ..., O7 and the midpoints of the segments, 10 points; n = 4: also the
        midpoints between consecutive points of the n = 2 chain, 20 points).
        O1, O2 and the segment O1-O2 are excluded: they lie on the axis of joint 1 and their distance
        from the cylinder does not depend on q (constant term without gradient).

        Barrier on the distance s = d - obstacle_radius from the cylinder surface, z = s / act_dist:
            B = 0                                     if s >= act_dist,
            B = -log z + z - 1                        if delta < s < act_dist,
            B = B(delta) + a (d^2 - (r + delta)^2)    if s <= delta (also inside the cylinder),
        with a < 0 such that the concave parabola in d has the same value and slope as the
        logarithmic branch at s = delta and its (finite) maximum on the axis d = 0. The term z - 1
        makes the slope zero at s = act_dist, so B is continuously differentiable for d > 0; the
        parabola depends on d^2 only (no sqrt, whose gradient is NaN at d = 0).

        Joint-limit penalty (quadratic hinge, zero inside the soft limits, continuously differentiable):
            P(q_i) = relu(q_i - (q_max,i - jl_margin))^2 + relu((q_min,i + jl_margin) - q_i)^2,
        with the position limits q_min, q_max of the URDF (joint_limits.yaml of franka_description).

        Args:
            - xbar: set-point (q_d, 0) of the active joints, shape (1, 2 * n_joints).
            - q_weight, dq_weight: weights of the joint position error and of the joint velocity.
            - alpha_u: weight of the performance-boosting torque u.
            - alpha_obst: weight of the obstacle barrier.
            - obstacle_center: (x, y) of the cylinder axis in the base frame fr3_link0 [m], or a sequence of
              K such pairs (one per cylinder).
            - obstacle_radius: radius r of the cylinders [m].
            - act_dist: distance from the surface below which the barrier is active [m].
            - barrier_delta: distance from the surface below which the parabola is used [m].
            - alpha_jl: weight of the joint-limit penalty [1/rad^2] (0: no penalty).
            - jl_margin: distance from the URDF limits at which the penalty starts [rad].
            - points_per_segment: points checked by the barrier on each segment O_i-O_{i+1}, i = 2, ..., 6.
            - n_joints: number of active joints of the nominal model.
            - urdf_path: URDF of the FR3, used to read the fixed placements of the joints.
            - loss_bound, sat_bound: optional saturation loss_bound * tanh(loss / sat_bound) of the total loss.
            - dtype: dtype of the rollouts (float64 for the FR3).
        """
        eye = torch.eye(n_joints, dtype=dtype)
        Q = torch.block_diag(q_weight * eye, dq_weight * eye)
        R = alpha_u * eye   # matrix, not a scalar: LQLossFH uses matmul
        # xbar is subtracted in forward: LQLossFH reshapes it to (state_dim, 1), which breaks for T > 1.
        # The bounds are applied to the total loss in forward, not to the LQ part only.
        super().__init__(Q=Q, R=R, loss_bound=None, sat_bound=None, xbar=None)
        self.xbar_franka = torch.as_tensor(xbar, dtype=dtype).reshape(1, 1, -1).to(device)
        self.total_loss_bound, self.total_sat_bound = loss_bound, sat_bound
        if self.total_loss_bound is not None:
            assert self.total_sat_bound is not None

        self.n_joints = n_joints
        self.alpha_obst = alpha_obst
        self.obstacle_center = torch.tensor(obstacle_center, dtype=dtype, device=device).reshape(-1, 2)   # (K, 2)
        assert 0 < barrier_delta < act_dist
        self.obstacle_radius, self.act_dist, self.barrier_delta = obstacle_radius, act_dist, barrier_delta
        assert points_per_segment >= 1
        self.points_per_segment = int(points_per_segment)

        # fixed placements of joints 1..7 w.r.t. the previous frame (all joints rotate about their z axis)
        import pinocchio as pin
        model = pin.buildModelFromUrdf(urdf_path)
        placements = [model.jointPlacements[model.getJointId(f'fr3_joint{i}')] for i in range(1, 8)]
        assert all(model.joints[model.getJointId(f'fr3_joint{i}')].shortname() == 'JointModelRZ'
                   for i in range(1, 8)), 'all FR3 joints are expected to rotate about their z axis'
        # position limits of the active joints (soft limits = URDF limits shrunk by jl_margin)
        idx_q = [model.joints[model.getJointId(f'fr3_joint{i}')].idx_q for i in range(1, n_joints + 1)]
        self.q_min = torch.tensor(model.lowerPositionLimit[idx_q], dtype=dtype, device=device)
        self.q_max = torch.tensor(model.upperPositionLimit[idx_q], dtype=dtype, device=device)
        self.alpha_jl, self.jl_margin = alpha_jl, jl_margin
        self.P_rot = torch.tensor(np.stack([P.rotation for P in placements]), dtype=dtype, device=device)
        self.P_trans = torch.tensor(np.stack([P.translation for P in placements]), dtype=dtype, device=device)

    # ---- kinematics ----
    def frame_origins(self, q):
        """
        Origins O1, ..., O7 of the frames fr3_link1, ..., fr3_link7 in the base frame.

        Args:
            - q: joint positions of the active joints, shape (..., n_joints).
        Return:
            - origins of shape (..., 7, 3). O7 does not depend on the (locked) joint 7.
        """
        batch_shape = q.shape[:-1]
        R = torch.eye(3, dtype=q.dtype, device=q.device).expand(*batch_shape, 3, 3)
        p = torch.zeros(*batch_shape, 3, dtype=q.dtype, device=q.device)
        P_rot, P_trans = self.P_rot.to(q), self.P_trans.to(q)
        origins = []
        for i in range(7):
            # T_i = T_{i-1} P_i Rz(q_i): the origin of frame i is the one of T_{i-1} P_i
            p = p + (R @ P_trans[i].unsqueeze(-1)).squeeze(-1)
            R = R @ P_rot[i]
            origins.append(p)
            if i < self.n_joints:
                c, s = torch.cos(q[..., i]), torch.sin(q[..., i])
                zero, one = torch.zeros_like(c), torch.ones_like(c)
                Rz = torch.stack([c, -s, zero, s, c, zero, zero, zero, one], dim=-1).reshape(*batch_shape, 3, 3)
                R = R @ Rz
        return torch.stack(origins, dim=-2)

    def barrier_points(self, xs):
        """
        Points of the arm checked by the barrier: O_i + k/n (O_{i+1} - O_i), i = 2, ..., 6, k = 1, ..., n,
        with n = points_per_segment (n = 2: O3, ..., O7 and the midpoints of O2-O3, ..., O6-O7).

        Args:
            - xs: tensor of shape (S, T, state_dim).
        Return:
            - points of shape (S, T, 5 * n, 3).
        """
        origins = self.frame_origins(xs[..., :self.n_joints])          # shape = (S, T, 7, 3)
        start, end = origins[..., 1:6, :], origins[..., 2:7, :]        # O2-O3, ..., O6-O7
        n = self.points_per_segment
        frac = torch.arange(1, n + 1, dtype=xs.dtype, device=xs.device) / n
        points = start.unsqueeze(-2) + frac.reshape(-1, 1) * (end - start).unsqueeze(-2)  # (S, T, 5, n, 3)
        return points.flatten(-3, -2)

    def distance_sq(self, xs):
        """
        Squared horizontal distances of the barrier points from the cylinder axes, shape (S, T, P * K) with
        P = 5 * points_per_segment points: entry P * k + p is the distance of the point p from the cylinder k.
        """
        points = self.barrier_points(xs)[..., :2].unsqueeze(-3)                     # shape = (S, T, 1, P, 2)
        centers = self.obstacle_center.to(xs).unsqueeze(-2)                          # shape = (K, 1, 2)
        return ((points - centers) ** 2).sum(-1).flatten(-2)

    # ---- obstacle barrier ----
    def barrier(self, d_sq):
        """
        Barrier B on the distance from the cylinder surface (see __init__).

        Args:
            - d_sq: squared distances from the cylinder axis, any shape.
        Return:
            - barrier value, same shape as d_sq.
        """
        r, act, delta = self.obstacle_radius, self.act_dist, self.barrier_delta
        d_join = r + delta                                    # axis distance where the parabola starts
        # logarithmic branch; clamp before the sqrt: torch.where differentiates both branches
        d = torch.sqrt(torch.clamp(d_sq, min=d_join ** 2))
        z = (d - r) / act
        log_branch = -torch.log(z) + z - 1
        # concave parabola in d with vertex on the axis, C1-joined at d = d_join
        z_join = delta / act
        b_join = -np.log(z_join) + z_join - 1
        a = (-1 / delta + 1 / act) / (2 * d_join)           # < 0
        quad_branch = b_join + a * (d_sq - d_join ** 2)
        value = torch.where(d_sq > d_join ** 2, log_branch, quad_branch)
        return torch.where(d_sq < (r + act) ** 2, value, torch.zeros_like(value))

    def f_loss_obst(self, xs):
        """Obstacle loss 1/T sum_t sum_k sum_p B(d_p,t), shape (S,)."""
        return self.barrier(self.distance_sq(xs)).sum(-1).mean(-1)

    # ---- joint limits ----
    def f_loss_joint_limits(self, xs):
        """Joint-limit penalty 1/T sum_t sum_i P(q_i,t), shape (S,)."""
        q = xs[..., :self.n_joints]
        upper = torch.relu(q - (self.q_max.to(xs) - self.jl_margin))
        lower = torch.relu((self.q_min.to(xs) + self.jl_margin) - q)
        return (upper ** 2 + lower ** 2).sum(-1).mean(-1)

    def count_joint_limit_violations(self, xs):
        """Number of (rollout, time step) pairs with at least one joint beyond the URDF limits, and of rollouts."""
        q = xs[..., :self.n_joints]
        violation = ((q > self.q_max.to(xs)) | (q < self.q_min.to(xs))).any(-1)   # shape = (S, T)
        return int(violation.sum().item()), int(violation.any(-1).sum().item())

    def count_collisions(self, xs, margin=0.0):
        """
        Count the collisions with the cylinders.

        Args:
            - xs: tensor of shape (S, T, state_dim).
            - margin: a point collides if its distance from the cylinder surface is < margin [m].
        Return:
            - number of (rollout, time step) pairs with at least one colliding point,
            - number of rollouts with at least one collision.
        """
        surface_dist = self.distance_sq(xs).sqrt() - self.obstacle_radius   # shape = (S, T, P * K)
        collision = (surface_dist < margin).any(-1)                          # shape = (S, T)
        return int(collision.sum().item()), int(collision.any(-1).sum().item())

    # ---- loss ----
    def forward(self, xs, us, reduction="mean"):
        """
        Compute loss.

        Args:
            - xs: tensor of shape (S, T, state_dim)
            - us: tensor of shape (S, T, in_dim)
            - reduction: "mean" (average over the S samples) or "none" (one loss per sample)

        Return:
            - loss of shape (1, 1), or (S,) if reduction == "none".
        """
        loss_lq = super().forward(xs - self.xbar_franka.to(xs), us, reduction="none")  # shape = (S,)
        loss_obst = self.alpha_obst * self.f_loss_obst(xs)                              # shape = (S,)
        loss_val = loss_lq + loss_obst
        if self.alpha_jl:
            loss_val = loss_val + self.alpha_jl * self.f_loss_joint_limits(xs)              # shape = (S,)
        # bound
        if self.total_sat_bound is not None:
            loss_val = torch.tanh(loss_val / self.total_sat_bound)
        if self.total_loss_bound is not None:
            loss_val = self.total_loss_bound * loss_val
        if reduction == "none":
            return loss_val                         # shape = (S,)
        return loss_val.mean().reshape(1, 1)        # shape = (1, 1)
