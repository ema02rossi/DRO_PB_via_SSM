"""Process-noise dataset for a PB controller running at a lower rate than the PD (default 100 Hz).

The raw rollouts (franka_ros2/pb_dataset/dataset_grezzo/rollout_XXXX.npz) contain the Gazebo
states at 1 kHz. For each rollout:
  1. the states of the active joints are subsampled every `substeps` steps: x_k = x(k * substeps * dt);
  2. the noise is recomputed with the nominal model of one PB step (substeps Euler steps of dt,
     u = 0 as in the data collection): w_k = x_k - f(x_{k-1}, 0) for k >= 1, w_0 = x_0 = (q_0, 0);
  3. as in costruisci_dataset.py: the sequences are cut or padded (repeating the last sample) to the
     length of the first rollout and Gaussian noise with std noise_std is added to the joint
     positions of w_0 only.
The noise is not obtained by subsampling the 1 kHz noise: the dynamics between two PB steps is
nonlinear, so w at 100 Hz is not a subsample (nor a sum) of w at 1 kHz.

Run from the thesis root:
  .venv/bin/python DRO_PB_via_SSM/plants/franka/subsample_dataset.py [--substeps 10]
"""
import argparse
import glob
import os
import sys as _sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))
from plants.franka.franka_sys import FrankaSystem

parser = argparse.ArgumentParser()
parser.add_argument('--raw-dir', default=os.path.expanduser('~/franka/franka_ros2/pb_dataset/dataset_grezzo'))
parser.add_argument('--substeps', type=int, default=10, help='PD steps (1 ms) per PB step.')
parser.add_argument('--noise-std', type=float, default=0.05,
                    help='[rad] std of the Gaussian noise added to the joint positions of w_0')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out', default=None, help='default: dataset_<rate>Hz.pt in this folder')
args = parser.parse_args()

files = sorted(glob.glob(os.path.join(args.raw_dir, 'rollout_*.npz')))
if not files:
    raise SystemExit(f'No rollout in {args.raw_dir}')
sys = FrankaSystem(substeps=args.substeps)
rate = round(1 / sys.dt_pb)
out = args.out or os.path.join(HERE, f'dataset_{rate}Hz.pt')


def load_w(path):
    raw = np.load(path)
    names = [str(n) for n in raw['active_joints']]
    assert names == sys.active_joints, f'{path}: active joints {names} != {sys.active_joints}'
    idx = [i for i in range(raw['q'].shape[1]) if f'fr3_joint{i + 1}' in names]
    x = torch.tensor(np.concatenate([raw['q'][::args.substeps, idx], raw['dq'][::args.substeps, idx]], axis=1))
    with torch.no_grad():
        f = sys.noiseless_forward(0, x[:-1].unsqueeze(1), torch.zeros(len(x) - 1, 1, sys.in_dim)).squeeze(1)
    w = torch.cat([x[:1], x[1:] - f], dim=0)
    w[0, sys.n_joints:] = 0.0          # w_0 = x_0 = (q_0, 0)
    return w                           # shape = (n_steps, state_dim)


def fit_length(seq, length):
    """Cut or pad (repeating the last sample) at the end to the given length."""
    if len(seq) >= length:
        return seq[:length]
    return torch.cat([seq, seq[-1:].repeat(length - len(seq), 1)], dim=0)


generator = torch.Generator().manual_seed(args.seed)
L = len(load_w(files[0]))
lengths, clean, noisy = [], [], []
for path in files:
    w = load_w(path)
    lengths.append(len(w))
    w = fit_length(w, L)
    clean.append(w)
    w = w.clone()
    w[0, :sys.n_joints] += args.noise_std * torch.randn(sys.n_joints, generator=generator, dtype=w.dtype)
    noisy.append(w)

dataset = torch.stack(noisy)  # (dataset_dim, num_step, state_dim)
torch.save({
    'dataset': dataset,
    'dataset_clean': torch.stack(clean),
    'noise_std': args.noise_std,
    'seed': args.seed,
    'num_step': L,
    'dt': sys.dt_pb,
    'substeps': args.substeps,
    'raw_lengths': torch.tensor(lengths),
    'files': [os.path.basename(f) for f in files],
}, out)
lengths = np.array(lengths)
print(f'{len(files)} rollouts at {rate} Hz; length of the first = {L} steps, '
      f'raw lengths min/mean/max = {lengths.min()}/{lengths.mean():.1f}/{lengths.max()}')
print(f'dataset shape {tuple(dataset.shape)} saved in {out}')
