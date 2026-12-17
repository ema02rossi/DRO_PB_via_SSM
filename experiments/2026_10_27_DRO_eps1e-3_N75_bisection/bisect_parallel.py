"""
Bisection on the Sinkhorn multiplier lambda (Algorithm 3 of Wang, Gao, Xie; same logic as
loss_functions/sinkhorn_loss.py::lambda_bisection), with the oracle calls of each round run in parallel.

Every oracle call is one run of minimal_example/run.py with --psi-eval True: it trains a controller with the given
lambda starting from the same initialization used by the sequential bisection, and logs Psi_hat(lambda).
Round 0 queries the three inner points of [0, lambda_max] in parallel; every following iteration queries the two
new points in parallel. Results: controllers/lambda_<value>_*/ and bisection.txt.

Usage:  ../../../.venv/bin/python bisect_parallel.py
"""
import os, re, glob, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_NAME = os.path.basename(HERE)
RUN_DIR = os.path.join(os.path.dirname(HERE), "minimal_example")
PYTHON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), ".venv", "bin", "python")

EPS, LAMBDA_MAX, MAX_ITER, TOTAL_THREADS = 1e-3, 6.25e4, 3, 16
COMMON = ["--num-rollouts", "100", "--std-process", "0.05", "--col-av", "True", "--col-loss", "barrier",
          "--epochs", "200", "--lr", "2e-3", "--early-stopping", "False", "--massai-gamma", "20",
          "--dro", "True", "--sinkhorn-eps", str(EPS), "--sinkhorn-estimator", "SG", "--sinkhorn-reference", "lebesgue",
          "--lambda-bisection", "False", "--psi-eval", "True"]
psi, folders = {}, {}


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(HERE, "bisection_driver.log"), "a") as f:
        f.write(line + "\n")


def completed(lam):
    """Folder of an oracle call for lam that already finished (its log contains Psi_hat), or None: allows resuming."""
    for folder in sorted(glob.glob(os.path.join(HERE, "controllers", "lambda_%g_*" % lam))):
        m = re.search(r"Psi_hat = ([-\d.]+)", open(os.path.join(folder, "log")).read())
        if m is not None:
            return folder, float(m.group(1))
    return None


def query(lams):
    """Run the oracle for all the lambdas not computed yet, in parallel; fill psi and folders."""
    for lam in lams:
        done = completed(lam) if lam not in psi else None
        if done is not None:
            folders[lam], psi[lam] = os.path.basename(done[0]), done[1]
            log(f"lambda = {lam:g} -> Psi_hat = {psi[lam]:.4f} (already computed, reused)")
    todo = [l for l in lams if l not in psi]
    if not todo:
        return
    threads = str(max(1, TOTAL_THREADS // len(todo)))
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    procs = {}
    for lam in todo:
        name = "lambda_%g" % lam
        cmd = [PYTHON, "-W", "ignore", "run.py", "--run-name", f"../../{EXP_NAME}/controllers/{name}",
               "--sinkhorn-lambda", repr(lam)] + COMMON
        out = open(os.path.join(HERE, "controllers", name + ".out"), "w")
        procs[lam] = (subprocess.Popen(cmd, cwd=RUN_DIR, env=env, stdout=out, stderr=subprocess.STDOUT), name)
        log(f"started lambda = {lam:g} (lambda*eps = {lam * EPS:.4g}), {threads} threads")
    for lam, (p, name) in procs.items():
        code = p.wait()
        folder = sorted(glob.glob(os.path.join(HERE, "controllers", name + "_*")))[-1]
        m = re.search(r"Psi_hat = ([-\d.]+)", open(os.path.join(folder, "log")).read())
        if code != 0 or m is None:
            raise RuntimeError(f"oracle for lambda = {lam:g} failed (exit code {code}), see {name}.out")
        psi[lam], folders[lam] = float(m.group(1)), os.path.basename(folder)
        log(f"lambda = {lam:g} -> Psi_hat = {psi[lam]:.4f}")


os.makedirs(os.path.join(HERE, "controllers"), exist_ok=True)
log(f"parallel bisection: eps = {EPS:g}, interval [0, {LAMBDA_MAX:g}], {MAX_ITER} iterations")
beta = [k * LAMBDA_MAX / 4 for k in range(5)]                           # beta_1 ... beta_5
query(beta[1:4])
i = min((1, 2, 3), key=lambda k: psi[beta[k]])
for t in range(1, MAX_ITER + 1):
    b1, b3, b5 = beta[i - 1], beta[i], beta[i + 1]                      # keep the minimum and its neighbors
    beta = [b1, (b1 + b3) / 2, b3, (b3 + b5) / 2, b5]
    query([beta[1], beta[3]])
    i = min((1, 2, 3), key=lambda k: psi[beta[k]])
    log(f"iteration {t}/{MAX_ITER}: interval [{beta[0]:g}, {beta[4]:g}], best lambda so far {beta[i]:g} (Psi = {psi[beta[i]]:.4f})")
lam_star = beta[i]

lines = [f"Parallel bisection, eps = {EPS:g}, interval [0, {LAMBDA_MAX:g}], {MAX_ITER} iterations, {len(psi)} trainings", "",
         f"{'lambda':>10s} {'lambda*eps':>10s} {'Psi_hat':>10s}  folder"]
for lam in sorted(psi):
    lines.append(f"{lam:10g} {lam * EPS:10.4g} {psi[lam]:10.4f}  {folders[lam]}" + ("   <-- lambda*" if lam == lam_star else ""))
lines.append(f"\nlambda* = {lam_star:g} -> controller in controllers/{folders[lam_star]}")
open(os.path.join(HERE, "bisection.txt"), "w").write("\n".join(lines) + "\n")
log("finished: lambda* = %g (%s)" % (lam_star, folders[lam_star]))
