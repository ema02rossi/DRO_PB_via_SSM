"""Export a trained PB controller for the deployment in the Gazebo container (pb_controller.py).

The container sees only ~/franka/franka_ros2 (mounted as /ros2_ws/src), so this script writes there
(default ~/franka/franka_ros2/pb_deploy):
  - neural_ssm/          copy of SSM/src/neural_ssm (the DeepSSM of Massai et al.)
  - ssm_massai.py        copy of controllers/ssm_massai.py (step-by-step wrapper, the operator M)
  - trained_controller.pt  state dict of M (ctl.emme) of the run
  - pb_config.json       architecture of M (read from the log of the run) and data of the pre-stabilized
                         plant: set-point, PD gains, locked joints, effort limits, PB sampling time,
                         training horizon;
                         cylinders of the loss (axes and radius), used by the node only to monitor the distances
  - test_io.pt           reference closed-loop rollout computed here with PerfBoostController + FrankaSystem
                         (input states and output torques), to check the deployed implementation

Run from the thesis root:
  .venv/bin/python DRO_PB_via_SSM/plants/franka/export_pb.py [--run <saved_results folder>]
"""
import argparse
import json
import os
import re
import shutil
import sys as _sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
_sys.path.insert(1, BASE_DIR)
from plants.franka.franka_sys import FrankaSystem, load_dataset, Q_DESIRED, KP, KV
from controllers.PB_controller import PerfBoostController

parser = argparse.ArgumentParser()
parser.add_argument('--run', default='perf_boost_franka_nominal_11_13_14_48_57',
                    help='folder in plants/franka/saved_results (or absolute path)')
parser.add_argument('--out', default=os.path.expanduser('~/franka/franka_ros2/pb_deploy'))
args = parser.parse_args()

run_dir = args.run if os.path.isabs(args.run) else os.path.join(HERE, 'saved_results', args.run)
with open(os.path.join(run_dir, 'log')) as f:
    line = next(l for l in f if '[INFO] arguments:' in l)
run_args = dict(re.findall(r'(\w+)=([^,]+)', line.split('[INFO] arguments:')[1]))
num = lambda k: float(run_args[k])
# list arguments contain commas: read them separately (runs before the two-cylinder version: one cylinder)
centers = re.search(r'obstacle_centers=\[([^\]]*)\]', line)
centers = [float(c) for c in centers.group(1).split(',')] if centers else [0.2171, 0.2171]

# ---- controller of the run, rebuilt with the same architecture ----
sys = FrankaSystem(substeps=int(run_args.get('substeps', 1)))
saturation = torch.tensor(sys.model.effortLimit) if run_args.get('saturate_u', 'False') == 'True' else None
zero_input = run_args.get('zero_input_after_w0', 'False') == 'True'   # runs before this option: False
arch = dict(param='l2ru', d_model=int(run_args['dim_internal']), d_state=int(run_args['dim_internal']),
            n_layers=2, gamma=num('massai_gamma'), train_gamma=True, ff='LGLU2', scale=1.0,
            d_hidden=4, nl_layers=3, init='eye', mode='loop')
ctl = PerfBoostController(noiseless_forward=sys.noiseless_forward, input_init=sys.x_init, output_init=sys.u_init,
                          nn_type='SSM_MASSAI', output_amplification=num('output_amplification'),
                          zero_input_after_w0=zero_input,
                          output_saturation=saturation, **{'massai_' + k: v for k, v in arch.items()})
ctl.emme.load_state_dict(torch.load(os.path.join(run_dir, 'trained_controller.pt'), map_location='cpu'))

# ---- files for the container ----
os.makedirs(args.out, exist_ok=True)
shutil.rmtree(os.path.join(args.out, 'neural_ssm'), ignore_errors=True)
shutil.copytree(os.path.join(BASE_DIR, '..', 'SSM', 'src', 'neural_ssm'), os.path.join(args.out, 'neural_ssm'),
                ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy(os.path.join(BASE_DIR, 'controllers', 'ssm_massai.py'), args.out)
shutil.copy(os.path.join(run_dir, 'trained_controller.pt'), args.out)
config = {
    'source_run': os.path.basename(os.path.normpath(run_dir)),
    'ssm': dict(dim_in=sys.state_dim, dim_out=sys.in_dim, **arch),
    'output_amplification': num('output_amplification'),
    'output_saturation': None if saturation is None else saturation.tolist(),
    'joint_names': [f'fr3_joint{i}' for i in range(1, 8)],
    'active_joints': sys.active_joints,
    'locked_joints': ['fr3_joint7'],
    'q_desired': Q_DESIRED, 'kp': KP, 'kv': KV,
    'dt': sys.h, 'substeps': sys.substeps,
    'horizon': num('horizon') if 'horizon' in run_args else None,   # [s] training horizon of the run
    'zero_input_after_w0': zero_input,   # switch used in training: M receives w_0, then zeros
    # cylinders of the loss
    'obstacles': {
        'centers': [centers[i:i + 2] for i in range(0, len(centers), 2)],
        'radius': num('obstacle_radius'),
        'points_per_segment': int(run_args.get('points_per_segment', 2)),   # runs before this option: 2
    },
}
with open(os.path.join(args.out, 'pb_config.json'), 'w') as f:
    json.dump(config, f, indent=2)

# ---- reference rollout (first validation-like sample of the dataset, horizon 1 s) ----
data = load_dataset(os.path.join(HERE, 'dataset.pt' if sys.substeps == 1 else 'dataset_%iHz.pt' % round(1 / sys.dt_pb)))
with torch.no_grad():
    x_log, _, u_log = sys.rollout(ctl, data[:1, :round(1.0 / sys.dt_pb)])
torch.save({'x': x_log[0], 'u': u_log[0]}, os.path.join(args.out, 'test_io.pt'))
print(f'exported {config["source_run"]} to {args.out}: amp {config["output_amplification"]}, gamma {arch["gamma"]}, '
      f'PB at {round(1 / sys.dt_pb)} Hz, saturation {config["output_saturation"]}')
print(f'reference rollout: {x_log.shape[1]} steps, max |u| = {u_log.abs().max():.2f} Nm')
