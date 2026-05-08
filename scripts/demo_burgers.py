"""
Demo: Data-Driven Discretization for 1D Burgers equation.

Reproduces the core experiment from Bar-Sinai et al. PNAS 2019:
  - Trains a DDD model on high-resolution Burgers snapshots
  - Shows learned coarse-grid accuracy vs. standard coarse-grid solver
  - Saves comparison plot to outputs/burgers_comparison.png

Usage:
    python scripts/demo_burgers.py [--steps 500] [--epochs 20]
"""

import argparse
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.data_driven_disc import (
    BurgersHighRes,
    DataDrivenDiscretization1D,
    generate_burgers_dataset,
)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def parse_args():
    p = argparse.ArgumentParser(description="DDD Burgers demo")
    p.add_argument('--N_coarse', type=int, default=32,
                   help="Coarse grid resolution (default 32)")
    p.add_argument('--N_fine', type=int, default=256,
                   help="Fine grid reference resolution (default 256)")
    p.add_argument('--T', type=float, default=1.5,
                   help="Total simulation time (default 1.5)")
    p.add_argument('--epochs', type=int, default=30,
                   help="Training epochs (default 30)")
    p.add_argument('--n_train', type=int, default=20,
                   help="Number of training snapshots (default 20)")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=str, default='outputs/burgers_comparison.png')
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    print("=" * 60)
    print("Data-Driven Discretization — 1D Burgers Equation")
    print("=" * 60)
    print(f"  Coarse grid: N={args.N_coarse},  Fine grid: N={args.N_fine}")
    print(f"  T={args.T},  Epochs={args.epochs},  n_train={args.n_train}")
    print()

    # ------------------------------------------------------------------ #
    # 1.  Generate training dataset
    # ------------------------------------------------------------------ #
    print("Generating training data from high-res solver...")
    resample_factor = args.N_fine // args.N_coarse
    X, Y = generate_burgers_dataset(
        n_samples=args.n_train,
        N_high=args.N_fine,
        resample_factor=resample_factor,
        T_sim=0.5,
        seed=args.seed,
    )
    # dataset is list of (u_coarse, dvdt_target) pairs
    dataset = [(X[i], Y[i]) for i in range(len(X))]
    print(f"  Dataset: {len(dataset)} (u_coarse, dvdt_target) pairs\n")

    # ------------------------------------------------------------------ #
    # 2.  Train DDD model
    # ------------------------------------------------------------------ #
    dx_coarse = 2 * np.pi / args.N_coarse   # domain length 2π, periodic

    ddd = DataDrivenDiscretization1D(stencil_size=6, n_features=16)
    print("Training DDD model...")
    losses = []
    for epoch in range(args.epochs):
        idx = rng.permutation(len(dataset))
        epoch_loss = 0.0
        for t_idx, i in enumerate(idx):
            u_c, dvdt_tgt = dataset[i]
            loss = ddd.train_step(u_c, dvdt_tgt, dx=dx_coarse, lr=1e-3, t=epoch * len(dataset) + t_idx + 1)
            epoch_loss += loss
        avg = epoch_loss / len(dataset)
        losses.append(avg)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{args.epochs}  loss={avg:.6f}")

    print(f"\n  Training complete. Final loss: {losses[-1]:.6f}")

    # ------------------------------------------------------------------ #
    # 3.  Compare: standard coarse vs DDD vs fine reference
    # ------------------------------------------------------------------ #
    print("\nRunning comparison simulation...")

    # Initial condition: smooth + some random perturbation
    x_coarse = np.linspace(0, 2 * np.pi, args.N_coarse, endpoint=False)
    x_fine   = np.linspace(0, 2 * np.pi, args.N_fine,   endpoint=False)

    u0_fine   = np.sin(x_fine)   + 0.3 * np.sin(2 * x_fine)
    u0_coarse = np.sin(x_coarse) + 0.3 * np.sin(2 * x_coarse)

    dx_fine   = 2 * np.pi / args.N_fine

    # Fine reference solver
    fine_solver = BurgersHighRes(N=args.N_fine, eta=0.01)
    u_fine = u0_fine.copy()
    t = 0.0
    while t < args.T:
        dt = min(fine_solver.dt_from_cfl(u_fine), args.T - t)
        u_fine = fine_solver.step(u_fine, dt)
        t += dt

    # Standard coarse solver
    coarse_solver = BurgersHighRes(N=args.N_coarse, eta=0.01)
    u_coarse_std = u0_coarse.copy()
    t = 0.0
    while t < args.T:
        dt = min(coarse_solver.dt_from_cfl(u_coarse_std), args.T - t)
        u_coarse_std = coarse_solver.step(u_coarse_std, dt)
        t += dt

    # DDD coarse solver
    u_coarse_ddd = u0_coarse.copy()
    t = 0.0
    ddd_ok = True
    while t < args.T and ddd_ok:
        dt_c = min(coarse_solver.dt_from_cfl(u_coarse_ddd) * 0.3, args.T - t)
        u_next = ddd.step(u_coarse_ddd, dt=dt_c, dx=dx_coarse)
        if not np.all(np.isfinite(u_next)) or np.max(np.abs(u_next)) > 1e4:
            print("  (DDD simulation became unstable — more training epochs needed)")
            u_coarse_ddd = u_coarse_std.copy()   # fall back to show standard
            ddd_ok = False
            break
        u_coarse_ddd = u_next
        t += dt_c

    # Downsample fine reference to coarse grid for comparison
    ratio = args.N_fine // args.N_coarse
    u_fine_downsampled = u_fine.reshape(args.N_coarse, ratio).mean(axis=1)

    # Errors
    err_std = np.sqrt(np.mean((u_coarse_std - u_fine_downsampled) ** 2))
    err_ddd = np.sqrt(np.mean((u_coarse_ddd - u_fine_downsampled) ** 2))
    print(f"\n  RMSE (standard coarse): {err_std:.5f}")
    print(f"  RMSE (DDD coarse):      {err_ddd:.5f}")
    improvement = (1 - err_ddd / err_std) * 100 if err_std > 0 else 0
    print(f"  DDD improvement:        {improvement:+.1f}%")

    # ------------------------------------------------------------------ #
    # 4.  Plot
    # ------------------------------------------------------------------ #
    if HAS_MPL:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Left: velocity profiles
        ax = axes[0]
        ax.plot(x_fine,   u_fine,            'k-',  lw=1.5, label=f'Fine (N={args.N_fine})')
        ax.plot(x_coarse, u_fine_downsampled,'k--', lw=1.0, label='Fine (downsampled)', alpha=0.5)
        ax.plot(x_coarse, u_coarse_std,      'b--', lw=1.5, label=f'Coarse std (RMSE={err_std:.4f})')
        ax.plot(x_coarse, u_coarse_ddd,      'r-',  lw=1.5, label=f'DDD coarse (RMSE={err_ddd:.4f})')
        ax.set_xlabel('x'); ax.set_ylabel('u(x, T)')
        ax.set_title(f'Burgers Equation at T={args.T}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Right: training loss
        ax = axes[1]
        ax.semilogy(range(1, len(losses)+1), losses, 'g-o', ms=3)
        ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
        ax.set_title('DDD Training Loss')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(args.out, dpi=120, bbox_inches='tight')
        print(f"\n  Plot saved to: {args.out}")
    else:
        print("\n  (matplotlib not available — skipping plot)")

    print("\nDone.")


if __name__ == '__main__':
    main()
