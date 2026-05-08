"""
Demo: ML-corrected CFD simulation of nozzle flow.

Reproduces the core workflow from the TUM DI-Lab 2021 report:
  - Builds a parametric 2D nozzle geometry
  - Runs 2D incompressible Navier-Stokes on a MAC grid
  - Applies EffectiveViscosity or ResidualForce correction model
  - Visualises the velocity field

Usage:
    python scripts/demo_nozzle.py [--model eff_visc|residual] [--steps 200]
"""

import argparse
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.solvers.stable_fluids import StableFluidsSolver
from src.models.correction_models import (
    EffectiveViscosityModel, ResidualForceModel, CombinedCorrectionModel
)
from src.data.wls_interpolation import build_nozzle_geometry

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def parse_args():
    p = argparse.ArgumentParser(description="ML-corrected nozzle flow demo")
    p.add_argument('--model', choices=['eff_visc', 'residual', 'combined', 'none'],
                   default='eff_visc', help="Correction model type (default: eff_visc)")
    p.add_argument('--nx', type=int, default=64, help="Grid width (default 64)")
    p.add_argument('--ny', type=int, default=32, help="Grid height (default 32)")
    p.add_argument('--steps', type=int, default=200,
                   help="Time steps to simulate (default 200)")
    p.add_argument('--inflow_vel', type=float, default=1.0,
                   help="Inflow velocity (default 1.0 m/s)")
    p.add_argument('--nu', type=float, default=1e-3,
                   help="Kinematic viscosity (default 1e-3)")
    p.add_argument('--out', type=str, default='outputs/nozzle_flow.png')
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("ML-Corrected 2D Nozzle Flow (Stable Fluids Solver)")
    print("=" * 60)
    print(f"  Grid: {args.nx}×{args.ny},  Steps: {args.steps}")
    print(f"  Inflow velocity: {args.inflow_vel} m/s,  nu: {args.nu}")
    print(f"  Correction model: {args.model}")
    print()

    dx = 1.0 / args.nx     # cell size (1 m domain)
    dt = 5e-4              # time step

    # ------------------------------------------------------------------ #
    # 1.  Build nozzle geometry (parametric, from TUM §4.1)
    # ------------------------------------------------------------------ #
    # Nozzle params matching TUM §4.1 Table 1 conventions
    # B=channel height (mm), C/D=nozzle width fractions, E=nozzle x-fraction, F=inflow vel
    nozzle_params = dict(B=30.0, C=0.25, D=0.25, E=0.35, F=args.inflow_vel)
    geom = build_nozzle_geometry(args.nx, args.ny, dx * 1000, **nozzle_params)
    obstacle   = geom['obstacle_mask']
    inflow_lo, inflow_hi = geom['inflow_rows']

    print(f"  Obstacle cells: {obstacle.sum()} / {args.nx*args.ny}")
    print(f"  Inflow rows: {inflow_lo}..{inflow_hi}")

    # ------------------------------------------------------------------ #
    # 2.  Initialise solver
    # ------------------------------------------------------------------ #
    solver = StableFluidsSolver(
        nx=args.nx, ny=args.ny, dx=dx,
        nu=args.nu,
        inflow_velocity=args.inflow_vel,
        inflow_row_range=(inflow_lo, inflow_hi),
        obstacle_mask=obstacle,
    )

    # ------------------------------------------------------------------ #
    # 3.  Initialise correction model
    # ------------------------------------------------------------------ #
    if args.model == 'eff_visc':
        model = EffectiveViscosityModel(nu0=args.nu, n_features=16, n_hidden_layers=2)
    elif args.model == 'residual':
        model = ResidualForceModel(n_features=16, n_hidden_layers=2)
    elif args.model == 'combined':
        model = CombinedCorrectionModel(nu0=args.nu, n_features=16, n_hidden_layers=2)
    else:
        model = None

    # ------------------------------------------------------------------ #
    # 4.  Run simulation
    # ------------------------------------------------------------------ #
    u, v = solver.u.copy(), solver.v.copy()
    history = []

    print(f"\nRunning {args.steps} steps...")
    for step in range(args.steps):
        if model is not None:
            bf, nu_eff = model(u, v)
        else:
            bf, nu_eff = None, None

        u, v, p = solver.step(u, v, dt, bf, nu_eff)

        if (step + 1) % 50 == 0:
            uc = 0.5 * (u[:, :-1] + u[:, 1:])
            vc = 0.5 * (v[:-1, :] + v[1:, :])
            mag = np.sqrt(uc**2 + vc**2)
            mag_max = np.nanmax(mag[~obstacle])
            print(f"  Step {step+1:4d}  |u|_max = {mag_max:.4f} m/s")
            history.append(mag_max)

    # ------------------------------------------------------------------ #
    # 5.  Visualise
    # ------------------------------------------------------------------ #
    if HAS_MPL:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

        uc = 0.5 * (u[:, :-1] + u[:, 1:])
        vc = 0.5 * (v[:-1, :] + v[1:, :])
        mag = np.sqrt(uc**2 + vc**2)
        mag[obstacle] = np.nan

        fig, axes = plt.subplots(2, 2, figsize=(14, 7))

        # 1. Velocity magnitude with geometry
        ax = axes[0, 0]
        im = ax.imshow(mag, origin='lower', cmap='viridis', aspect='auto')
        obs_rgba = np.zeros((*obstacle.shape, 4))
        obs_rgba[obstacle] = [0.3, 0.3, 0.3, 1.0]
        ax.imshow(obs_rgba, origin='lower', aspect='auto')
        plt.colorbar(im, ax=ax, label='|u| (m/s)')
        ax.set_title(f'Velocity Magnitude — model={args.model}')
        ax.set_xlabel('x'); ax.set_ylabel('y')

        # 2. Streamlines (coarser quiver for clarity)
        ax = axes[0, 1]
        skip = max(1, args.ny // 12)
        y_idx, x_idx = np.mgrid[0:args.ny:skip, 0:args.nx:skip]
        ax.imshow(mag, origin='lower', cmap='viridis', aspect='auto', alpha=0.6)
        ax.imshow(obs_rgba, origin='lower', aspect='auto')
        ax.quiver(x_idx, y_idx,
                  uc[::skip, ::skip], vc[::skip, ::skip],
                  scale=None, alpha=0.8, color='white', width=0.003)
        ax.set_title('Velocity Field (quiver)')
        ax.set_xlabel('x'); ax.set_ylabel('y')

        # 3. u-component
        ax = axes[1, 0]
        uc_plot = uc.copy(); uc_plot[obstacle] = np.nan
        im3 = ax.imshow(uc_plot, origin='lower', cmap='RdBu_r', aspect='auto')
        ax.imshow(obs_rgba, origin='lower', aspect='auto')
        plt.colorbar(im3, ax=ax, label='u (m/s)')
        ax.set_title('u-velocity (x-component)')
        ax.set_xlabel('x'); ax.set_ylabel('y')

        # 4. Convergence history
        ax = axes[1, 1]
        steps_hist = [50 * (i+1) for i in range(len(history))]
        ax.plot(steps_hist, history, 'b-o', ms=5)
        ax.set_xlabel('Step'); ax.set_ylabel('|u|_max (m/s)')
        ax.set_title('Max Velocity Convergence History')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(args.out, dpi=120, bbox_inches='tight')
        print(f"\n  Plot saved to: {args.out}")

    else:
        # Text summary
        uc = 0.5 * (u[:, :-1] + u[:, 1:])
        vc = 0.5 * (v[:-1, :] + v[1:, :])
        mag = np.sqrt(uc**2 + vc**2)
        mag[obstacle] = 0
        print(f"\n  Final |u|_max = {mag.max():.4f} m/s")
        print("  (matplotlib not available — skipping plot)")

    print("\nDone.")


if __name__ == '__main__':
    main()
