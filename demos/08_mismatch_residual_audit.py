#!/usr/bin/env python3
"""Demo 08: sampling-free model audit via the mismatch residual (Prop 6.1).

Operationalizes the model-validation channel of the companion paper
"Information Dynamics of Generative Models":

    R = A_est Sigma_data + Sigma_data A_est^T - T_est I,      (SGD convention)

for training-like dynamics d_theta = -A theta dt + sqrt(T) dW. R = 0 is the
stationarity condition: the estimated drift reproduces the data covariance
exactly when the residual vanishes. Its information decomposition

    Delta(dC/dt) = tr(R B^2) = ||R||_F ||B^2||_F eta_R

separates residual intensity (||R||_F) from alignment (eta_R), and the
trace/traceless split probes two different failure modes:

- trace part of R   -> contraction-channel error (wrong overall scale of A,
  wrong temperature T);
- traceless part    -> shear-channel error (anisotropy mis-learned, e.g. a
  rotated or distorted Hessian estimate).

Protocol: simulate a stationary Ornstein--Uhlenbeck process with known drift
A and temperature T; estimate (A_est, T_est) from discrete trajectories by
least squares; then audit three arms:

- clean:      no fault; R ~ estimation noise only.
- trace fault: A_est is scaled by 0.85 (learning-rate/temperature-style error).
- shear fault: a random traceless symmetric perturbation is added to A_est
  (anisotropy mis-learned).

The clean arm calibrates the estimation-noise floor; each fault arm should
light up primarily in the component the paper says it probes. Unlike FID,
this audit never draws a sample from the model: it only checks whether the
learned dynamics is consistent with the data covariance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demos._utils import RESULTS, seed_everything, write_csv


def simulate_ou(a_true: np.ndarray, temperature: float, *, n_samples: int, dt: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Euler--Maruyama samples of d_theta = -A theta dt + sqrt(T) dW, discarding burn-in."""
    rng = np.random.default_rng(seed)
    n = a_true.shape[0]
    theta = np.zeros(n)
    burn = 5000
    for _ in range(burn):
        theta = theta - a_true @ theta * dt + np.sqrt(temperature * dt) * rng.standard_normal(n)
    xs = np.empty((n_samples, n))
    ys = np.empty((n_samples, n))
    for k in range(n_samples):
        xs[k] = theta
        theta = theta - a_true @ theta * dt + np.sqrt(temperature * dt) * rng.standard_normal(n)
        ys[k] = theta
    return xs, ys


def estimate_drift(xs: np.ndarray, ys: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
    """Least-squares estimate of (A_est, T_est) from consecutive samples."""
    n = xs.shape[1]
    # theta_{k+1} = (I - A dt) theta_k + noise  =>  M = I - A dt
    m_est = np.linalg.lstsq(xs, ys, rcond=None)[0].T
    a_est = (np.eye(n) - m_est) / dt
    residuals = ys - xs @ m_est.T
    noise_cov = residuals.T @ residuals / len(xs)
    t_est = float(np.trace(noise_cov) / (n * dt))
    return a_est, t_est


def audit(a_est: np.ndarray, t_est: float, sigma_data: np.ndarray) -> dict:
    n = sigma_data.shape[0]
    b = np.linalg.inv(sigma_data)
    r = a_est @ sigma_data + sigma_data @ a_est.T - t_est * np.eye(n)
    r_trace = float(np.trace(r) / n)
    r_tl = r - np.trace(r) / n * np.eye(n)
    norm_r = float(np.linalg.norm(r, "fro"))
    norm_b2 = float(np.linalg.norm(b @ b, "fro"))
    eta_r = float(np.sum(r * (b @ b)) / (norm_r * norm_b2)) if norm_r > 0 else 0.0
    delta_dcdt = float(np.trace(r @ b @ b))
    return {
        "trace_part": r_trace,
        "traceless_norm": float(np.linalg.norm(r_tl, "fro")),
        "norm_r": norm_r,
        "eta_r": eta_r,
        "delta_dcdt": delta_dcdt,
    }


def plot_audit(arms: dict[str, dict], output_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    names = list(arms)
    colors = {"clean": "#64748b", "trace_fault": "#d97706", "shear_fault": "#dc2626"}

    axes[0].bar(names, [arms[k]["trace_part"] for k in names], color=[colors[k] for k in names])
    axes[0].set(title="Trace part of R (contraction error)", ylabel="tr(R)/n")
    axes[1].bar(names, [arms[k]["traceless_norm"] for k in names], color=[colors[k] for k in names])
    axes[1].set(title="||R_traceless||_F (shear error)", ylabel="Frobenius norm")
    axes[2].bar(names, [arms[k]["delta_dcdt"] for k in names], color=[colors[k] for k in names])
    axes[2].set(title="Delta(dC/dt) = tr(R B^2) (info-production error)", ylabel="tr(R B^2)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Mismatch residual audit — which component lights up localizes the fault",
                 fontsize=13, fontweight="bold")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--samples", type=int, default=60000)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--shear-fault-scale", type=float, default=0.35)
    parser.add_argument("--trace-fault-scale", type=float, default=0.85)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    seed_everything(args.seed)

    rng = np.random.default_rng(args.seed)
    shear = rng.standard_normal((args.n, args.n))
    shear = (shear + shear.T) / 2
    shear = shear / np.max(np.abs(np.linalg.eigvalsh(shear)))
    a_true = 1.0 * np.eye(args.n) + 0.5 * shear

    xs, ys = simulate_ou(a_true, args.temperature, n_samples=args.samples, dt=args.dt, seed=args.seed + 1)
    sigma_data = np.cov(xs.T)
    a_est, t_est = estimate_drift(xs, ys, args.dt)
    print(f"Estimation noise floor: ||A_est - A_true||_F = {np.linalg.norm(a_est - a_true, 'fro'):.4f}, "
          f"T_est = {t_est:.4f} (true {args.temperature})")

    shear_fault = rng.standard_normal((args.n, args.n))
    shear_fault = (shear_fault + shear_fault.T) / 2
    shear_fault = shear_fault - np.trace(shear_fault) / args.n * np.eye(args.n)
    shear_fault = shear_fault / np.linalg.norm(shear_fault, "fro")

    arms = {
        "clean": (a_est, t_est),
        "trace_fault": (args.trace_fault_scale * a_est, t_est),
        "shear_fault": (a_est + args.shear_fault_scale * np.linalg.norm(a_est, "fro") * shear_fault, t_est),
    }
    results = {name: audit(a, t, sigma_data) for name, (a, t) in arms.items()}

    floor = results["clean"]["norm_r"]
    rows = []
    for name, res in results.items():
        print(f"{name:>12}: ||R||_F={res['norm_r']:.4f} (x{res['norm_r']/floor:.1f} floor), "
              f"tr(R)/n={res['trace_part']:+.4f}, ||R_tl||_F={res['traceless_norm']:.4f}, "
              f"eta_R={res['eta_r']:+.3f}, Delta(dC/dt)={res['delta_dcdt']:+.4f}")
        rows.append({"arm": name, **res})
    print(f"clean-arm floor ||R||_F = {floor:.4f}: pure estimation noise; a real fault "
          f"lights up its component well above this floor.")
    print("Scope: R = 0 is the stationarity condition; the residual audits the stationary "
          "footprint of the learned drift, not transient behavior.")

    figure = plot_audit(results, args.output_dir / "mismatch_residual_audit.png")
    write_csv(args.output_dir / "mismatch_residual_audit.csv", rows)
    print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
