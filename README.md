# Distributionally Robust Performance Boosting Controllers with Sinkhorn Ambiguity Sets

This is the code for the Master's thesis **"Design of Distributionally Robust Performance
Boosting Controllers with Sinkhorn Ambiguity Sets"**:

- **Author:** Emanuele Rossi
- **Degree:** MSc in Robotics and Automation, University of Pisa, academic year 2025/2026
- **Supervisors:** Prof. Manolo Garabini (University of Pisa) and Prof. Giancarlo Ferrari
  Trecate (EPFL)
- **Co-supervisor:** Dr. Riccardo Cescon (EPFL)

The full thesis and a short summary are in [`thesis/`](thesis):

- `main_english_version.pdf` is the full thesis (111 pages).
- `summary.pdf` is an 11-page summary.

---

## Overview

The **Performance Boosting (PB)** framework controls a pre-stabilised nonlinear system with a
neural operator $\mathcal{M}$ that has a finite $\ell_2$ gain. Training is unconstrained: any value
of the network parameters keeps the closed loop stable. The control input is computed from the
reconstructed disturbance:

$$
u_t = \mathcal{M}(\hat w_{t:0}), \qquad \hat w_t = x_t - f(x_{t-1}, u_{t-1}).
$$

Standard PB minimises the **empirical mean** of the cost over the training disturbances (sample
average approximation, SAA). Its performance can drop when the disturbances met in practice
differ from the training ones.

This thesis reformulates PB as a **Distributionally Robust Optimization (DRO)** problem. It
minimises the worst-case expected cost over a **Sinkhorn ambiguity set** around the empirical
distribution, and solves it with the dual reformulation of Wang, Gao and Xie:

$$
\min_\theta \ \min_{\lambda \ge 0}\ \lambda\bar\rho \;+\; \mathbb{E}_{w\sim\hat P}\Big[\lambda\epsilon \log \mathbb{E}_{z\sim\mathbb{Q}_{w,\epsilon}} e^{f_\theta(z)/(\lambda\epsilon)}\Big].
$$

The main ingredients are:

- **Operator $\mathcal{M}$.** A deep state-space model with an **L2RU** core from the
  `neural_ssm` library (Massai, Zakwan and Ferrari-Trecate). Its $\ell_2$ gain has a certified
  bound $\hat\gamma$ (`controllers/ssm_massai.py`, `l2ru_ssm.py`).
- **Sinkhorn DRO loss.** Perturbed disturbance sequences $z \sim \mathcal{N}(w, \epsilon I)$ are
  combined with a stable log-sum-exp and the **SG** or **RT-MLMC** gradient estimators
  (`loss_functions/sinkhorn_loss.py`).
- **Search for the multiplier $\lambda$.** A five-point bisection on the dual objective
  $\hat\Psi(\lambda)$, where each evaluation trains a controller. The evaluations of one step can
  run in parallel.
- **Three test cases:**
  - the two-robot **"mountains" scenario**, with collision and obstacle avoidance;
  - a **Franka Research 3** manipulator under PD + gravity compensation, which must avoid two
    cylinders. Training is done here; deployment uses ROS 2 Jazzy and Gazebo Harmonic;
  - an **LTI benchmark** with a closed-form gradient, used to measure the bias of the SG and
    MLMC estimators.

---

## Repository layout

```
.
├── config.py                  # torch device selection, adds the repo root to sys.path
├── assistive_functions.py     # logging helpers
├── l2ru_ssm.py                # L2RU state-space model in the notation of the L2RU paper
├── controllers/
│   ├── PB_controller.py       # PerfBoostController: disturbance reconstruction, rollout, training (fit), early stopping
│   ├── ssm_massai.py          # SSMMassai: step-by-step wrapper of neural_ssm.DeepSSM (certified ℓ2 gain)
│   ├── ssm.py, non_linearities.py, contractive_ren.py   # original PB operators (LRU-based SSM, REN)
│   └── linear_feedback.py     # (causal) linear feedback baselines for the LTI benchmark
├── loss_functions/
│   ├── sinkhorn_loss.py       # SinkhornDROLoss, rho_bar, dual_objective, lambda_bisection
│   ├── robots_loss.py         # mountains scenario cost (tracking + log-barrier collisions + obstacles)
│   ├── franka_loss.py         # FR3 cost (LQ + log barriers on the distances from the cylinders)
│   └── lq_loss.py             # finite-horizon LQ cost
├── plants/
│   ├── robots/                # two point-mass vehicles with nonlinear friction + P controller; dataset generation
│   ├── franka/                # FR3 pre-stabilised model (Pinocchio), training script, export to ROS 2
│   └── LTI/                   # LTI plant, random stable systems, dataset
├── experiments/
│   ├── minimal_example/       # mountains scenario: run.py + arg_parser.py (nominal PB, DRO, λ bisection)
│   ├── LTI/                   # LTI benchmark with linear and PB controllers
│   ├── 2026_10_19_* … 2026_10_28_*   # dated experiment campaigns (README.txt, logs, results, evaluation scripts)
│   ├── 2026_11_02_gradient_bias_SG_vs_MLMC/   # bias of SG / RT-MLMC / MLMC gradient estimators
│   └── 2026_11_15_thesis_figures/            # scripts that produce the thesis figures and tables
└── thesis/
    ├── main_english_version.pdf
    └── summary.pdf
```

Each dated folder in `experiments/` has a `README.txt` that describes the setting, plus training
logs, `results.txt` and evaluation or plotting scripts.

---

## Installation

The code needs **Python ≥ 3.10**, **PyTorch ≥ 2.2**, NumPy, SciPy and Matplotlib. It also needs
the following:

- **`neural_ssm`** from [DecodEPFL/SSM](https://github.com/DecodEPFL/SSM), together with its
  dependency `deel-torchlip`. `controllers/ssm_massai.py` and `l2ru_ssm.py` look for it in a
  **sibling folder** `../SSM/src`. You can clone it next to this repository, or install it in
  your environment:

  ```bash
  git clone https://github.com/DecodEPFL/SSM.git ../SSM
  pip install -e ../SSM          # also installs deel-torchlip
  ```

- **Pinocchio**, needed only for the Franka FR3 experiment (`pip install pin`).

The computations run on CPU. `config.py` forces `device = cpu`.

---

## Usage

### Mountains scenario (two robots)

```bash
cd experiments/minimal_example
python run.py --dro False                                  # nominal PB (SAA)
python run.py --dro True --lambda-bisection False \
              --sinkhorn-lambda 5e5 --sinkhorn-eps 1e-4    # Sinkhorn DRO with a fixed λ
python run.py --dro True --lambda-bisection True \
              --sinkhorn-eps 1e-3 --lambda-max 2e6         # Sinkhorn DRO with bisection on λ
```

Main options (see `arg_parser.py` for all of them):

| Group | Options |
|---|---|
| Dataset | `--num-rollouts`, `--horizon`, `--std-init-plant`, `--std-process` |
| Operator | `--nn-type`, `--dim-internal`, `--massai-gamma`, `--output-amplification` |
| Cost | `--col-loss {barrier,inverse}`, `--alpha-col`, `--alpha-obst`, `--barrier-delta` |
| DRO | `--sinkhorn-eps`, `--sinkhorn-level`, `--sinkhorn-estimator {SG,RT-MLMC}`, `--sinkhorn-reference` |
| Training | `--epochs`, `--lr`, `--batch-size`, `--early-stopping`, `--return-best` |

Results (trained controller, logs and trajectory plots) are saved in `saved_results/`.

### Franka Research 3

Run from the folder that contains this repository:

```bash
python DRO_PB_via_SSM/plants/franka/run.py --epochs 50 --dro False   # nominal PB
python DRO_PB_via_SSM/plants/franka/run.py --dro True                 # Sinkhorn DRO, fixed λ
```

`plants/franka/export_pb.py` exports the trained operator, the configuration and a reference
rollout. These are used by the `pb_controller` ROS 2 node in the Gazebo simulation, which is
described in Section 4.2.4 of the thesis.

The disturbance datasets `plants/franka/dataset*.pt` are **not included** (see `.gitignore`).
They are collected in Gazebo with the PD controller alone.

### LTI benchmark and gradient-estimator bias

```bash
cd experiments/LTI && python run.py
cd experiments/2026_11_02_gradient_bias_SG_vs_MLMC && python gradient_bias.py
```

### Thesis figures

`experiments/2026_11_15_thesis_figures/make_figures.py` rebuilds the figures and tables of the
mountains scenario from the trained controllers in the dated experiment folders. Add `--en` for
English labels.

The test sets (`data/*.pt`) and the trained-model weights are not versioned, so those
experiments must be re-run first.

---

## Credits

- The Performance Boosting code base (`controllers/PB_controller.py`, `contractive_ren.py`,
  `ssm.py`, `plants/robots`, `plants/LTI`, …) extends
  [DecodEPFL/perf-boost-base](https://github.com/DecodEPFL/perf-boost-base) by M. Ghoddousi
  Boroujeni and C. L. Galimberti. It accompanies the paper *"Learning to Boost the Performance
  of Stable Nonlinear Systems"* (L. Furieri, C. L. Galimberti, G. Ferrari-Trecate). That code is
  released under **CC-BY-4.0**.
- The certified SSM operator comes from the `neural_ssm` library
  ([DecodEPFL/SSM](https://github.com/DecodEPFL/SSM)) by L. Massai, M. Zakwan and
  G. Ferrari-Trecate (L2RU).
- The Sinkhorn DRO formulation and the dual reformulation follow J. Wang, R. Gao and Y. Xie,
  *"Sinkhorn Distributionally Robust Optimization"*.
- `plants/franka/fr3.urdf` is the description of the Franka Research 3 robot from
  [franka_ros2](https://github.com/frankarobotics/franka_ros2).
