"""
Visualisation utilities for CFD simulation results.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from typing import Optional


def plot_velocity_field(u: np.ndarray, v: np.ndarray,
                         obstacle: np.ndarray | None = None,
                         title: str = '',
                         ax: plt.Axes | None = None,
                         cmap: str = 'viridis',
                         vmin: float | None = None,
                         vmax: float | None = None) -> plt.Figure:
    """
    Plot velocity magnitude on cell centres with optional quiver overlay.
    """
    uc = 0.5 * (u[:, :-1] + u[:, 1:])
    vc = 0.5 * (v[:-1, :] + v[1:, :])
    mag = np.sqrt(uc**2 + vc**2)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3))
    else:
        fig = ax.figure

    if obstacle is not None:
        mag_show = np.ma.masked_where(obstacle, mag)
    else:
        mag_show = mag

    im = ax.imshow(mag_show, origin='lower', cmap=cmap,
                   vmin=vmin, vmax=vmax, aspect='auto')
    plt.colorbar(im, ax=ax, label='|v| (m/s)')

    # Quiver on subsampled grid
    ny, nx = mag.shape
    step = max(1, min(ny, nx) // 16)
    y_q, x_q = np.mgrid[0:ny:step, 0:nx:step]
    ax.quiver(x_q, y_q, uc[::step, ::step], vc[::step, ::step],
              color='white', alpha=0.5, scale=None)

    ax.set_title(title)
    ax.set_xlabel('x (grid)')
    ax.set_ylabel('y (grid)')
    return fig


def plot_comparison(u_plain: np.ndarray, v_plain: np.ndarray,
                    u_corrected: np.ndarray, v_corrected: np.ndarray,
                    u_target: np.ndarray, v_target: np.ndarray,
                    obstacle: np.ndarray | None = None,
                    save_path: str | None = None) -> plt.Figure:
    """
    3-panel comparison: plain / corrected / target + difference.
    Mirrors Figure 19 of the TUM DI-Lab report.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    def mag(u, v):
        uc = 0.5 * (u[:, :-1] + u[:, 1:])
        vc = 0.5 * (v[:-1, :] + v[1:, :])
        return np.sqrt(uc**2 + vc**2)

    mag_plain = mag(u_plain, v_plain)
    mag_corr  = mag(u_corrected, v_corrected)
    mag_tgt   = mag(u_target, v_target)

    vmin = min(mag_plain.min(), mag_corr.min(), mag_tgt.min())
    vmax = max(mag_plain.max(), mag_corr.max(), mag_tgt.max())

    def imshow(ax, data, title, cmap='viridis', diff=False):
        if obstacle is not None:
            data = np.ma.masked_where(obstacle, data)
        im = ax.imshow(data, origin='lower', cmap=cmap, aspect='auto',
                       vmin=(None if diff else vmin),
                       vmax=(None if diff else vmax))
        ax.set_title(title, fontsize=11)
        plt.colorbar(im, ax=ax)

    imshow(axes[0], mag_corr,  'Corrected',  cmap='viridis')
    imshow(axes[1], mag_tgt,   'Target',     cmap='viridis')
    imshow(axes[2], np.abs(mag_corr - mag_plain), 'Difference to plain',
           cmap='hot', diff=True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_training_history(history: dict,
                           save_path: str | None = None) -> plt.Figure:
    """
    Plot training and evaluation loss curves.
    Mirrors Figure 14 of the TUM DI-Lab report.
    """
    fig, ax1 = plt.subplots(figsize=(8, 4))
    color1, color2 = '#1f77b4', '#ff7f0e'

    if 'train_loss' in history and history['train_loss']:
        epochs = history.get('epoch', range(len(history['train_loss'])))
        ax1.plot(epochs, history['train_loss'], color=color1,
                 label='Training Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_yscale('log')

    if 'eval_loss' in history and history['eval_loss']:
        ax2 = ax1.twinx()
        eval_epochs = np.linspace(0, len(history['train_loss']) - 1,
                                  len(history['eval_loss']))
        ax2.plot(eval_epochs, history['eval_loss'], color=color2,
                 label='Eval Loss', linewidth=2, linestyle='--')
        ax2.set_ylabel('Eval Loss', color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)

    ax1.set_title('Training History')
    ax1.legend(loc='upper right')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_velocity_convergence(history: list,
                               dt: float,
                               save_path: str | None = None) -> plt.Figure:
    """
    Plot |u(n+1) - u(n)| vs time step.
    Mirrors Figure 8 of the TUM DI-Lab report.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    steps, changes = zip(*history)
    times = np.array(steps) * dt
    ax.semilogy(times, changes, linewidth=2, color='steelblue')
    ax.axhline(1e-6, color='red', linestyle='--', alpha=0.6,
               label='Convergence threshold')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('|Δu|')
    ax.set_title('Velocity Field Convergence')
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_gradient_distributions(grad_magnitudes: dict,
                                 save_path: str | None = None) -> plt.Figure:
    """
    Plot gradient component distributions for different T values.
    Mirrors Figure 13 of the TUM DI-Lab report (exploding gradients).
    """
    T_values = sorted(grad_magnitudes.keys())
    n = len(T_values)
    fig, axes = plt.subplots(n, 1, figsize=(8, 3 * n), squeeze=False)

    for idx, T in enumerate(T_values):
        grads = np.abs(grad_magnitudes[T])
        ax = axes[idx, 0]
        ax.hist(grads, bins=50, color='steelblue', edgecolor='none',
                log=True)
        ax.set_title(f'T={T}  (max={grads.max():.2e})')
        ax.set_xlabel('Gradient magnitude')
        ax.set_ylabel('Count')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_1d_comparison(x: np.ndarray,
                        v_pred: np.ndarray,
                        v_exact: np.ndarray,
                        v_baseline: np.ndarray | None = None,
                        title: str = '',
                        save_path: str | None = None) -> plt.Figure:
    """
    Plot 1D solution comparison (for data-driven discretization).
    Mirrors Figure 3 of Bar-Sinai et al. PNAS 2019.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, v_exact,    color='black', linewidth=2, label='Exact')
    ax.plot(x, v_pred,     color='steelblue', linewidth=2, linestyle='--',
            label='Neural Net')
    if v_baseline is not None:
        ax.plot(x, v_baseline, color='tomato', linewidth=1, linestyle=':',
                label='Baseline FD')
    ax.set_xlabel('x')
    ax.set_ylabel('v(x)')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig
