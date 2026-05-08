"""
Correction Models — TUM DI-Lab §3.3
=====================================

Two types of corrections are implemented, both wrapping a LocalFCNN:

1. **EffectiveViscosityModel**
   Extends the diffusion term by replacing the constant kinematic viscosity ν
   with a velocity-dependent functional:
       ν(x) → ν₀ + νθ(u, v)
   The model predicts a non-negative viscosity correction field νθ on the
   cell-centred grid, which is then added to the base material viscosity ν₀.
   This allows recovery of eddy-viscosity effects (can be negative per [18,23]).

2. **ResidualForceModel**
   Replaces the constant external body force with a velocity-dependent field:
       f → f₀ + fθ(u, v)
   The model predicts a body force on the cell-centred grid (2 channels for
   the x and y components). This is the "control term" analogue of [6].

Both models share the same local architecture described in §6.1 and
apply corrections that are:
  • local  — limited to a k×k neighbourhood
  • time-independent — applied identically at every solver step
  • strongly coupled — corrections feed back through the differentiable solver

References:
    TUM DI-Lab 2021, §3.3.
    Holl et al. (2020). Learning to Control PDEs with Differentiable Physics. [6]
    Sivashinsky & Yakhot (1985). Negative viscosity effect in large-scale flows. [18]
"""

import numpy as np
from .local_fcnn import LocalFCNN


class EffectiveViscosityModel:
    """
    Predicts a cell-centred viscosity correction  νθ(u,v) ≥ 0.

    The total effective viscosity delivered to the solver's diffusion step is:
        ν_eff(x) = ν₀ + νθ(x)

    Architecture:  LocalFCNN(d_in=2, d_out=1, kernel_size=k, n_features=n)
    """

    def __init__(self, nu0: float = 1e-3,
                 kernel_size: int = 3,
                 n_features: int = 8,
                 n_hidden_layers: int = 3,
                 seed: int = 42,
                 allow_negative: bool = True):
        """
        Parameters
        ----------
        nu0            : base (material) kinematic viscosity
        allow_negative : if True, νθ can be negative (eddy viscosity regime)
                         if False, softplus activation ensures ν_eff ≥ ν₀
        """
        self.nu0 = nu0
        self.allow_negative = allow_negative
        self.net = LocalFCNN(d_in=2, d_out=1,
                             kernel_size=kernel_size,
                             n_features=n_features,
                             n_hidden_layers=n_hidden_layers,
                             seed=seed)

    def __call__(self, u: np.ndarray, v: np.ndarray) -> tuple:
        """
        Compute correction and return (body_force=None, nu_eff).

        Parameters
        ----------
        u : (ny, nx+1) horizontal velocity (staggered)
        v : (ny+1, nx) vertical velocity (staggered)

        Returns
        -------
        body_force : None   (this model does not add a body force)
        nu_eff     : (ny, nx) effective viscosity field
        """
        x = self._build_input(u, v)          # (2, ny, nx)
        nu_theta = self.net.forward(x)       # (1, ny, nx) or (ny, nx)
        if nu_theta.ndim == 3:
            nu_theta = nu_theta[0]           # → (ny, nx)

        if not self.allow_negative:
            # softplus to ensure ν_eff ≥ ν₀
            nu_theta = np.log1p(np.exp(nu_theta))

        nu_eff = self.nu0 + nu_theta
        return None, nu_eff

    def _build_input(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        Interpolate staggered velocities to cell centres and stack as
        2-channel input (d_in=2, H=ny, W=nx).
        """
        ny, nx = u.shape[0], u.shape[1] - 1
        # u at cell centres
        uc = 0.5 * (u[:, :-1] + u[:, 1:])     # (ny, nx)
        # v at cell centres
        vc = 0.5 * (v[:-1, :] + v[1:, :])     # (ny, nx)
        return np.stack([uc, vc], axis=0)       # (2, ny, nx)

    def param_count(self) -> int:
        return self.net.param_count()


class ResidualForceModel:
    """
    Predicts a cell-centred body force  fθ(u,v)  with 2 components.

    The force is injected in Step 1 of the stable-fluids scheme.

    Architecture:  LocalFCNN(d_in=2, d_out=2, kernel_size=k, n_features=n)
    """

    def __init__(self, kernel_size: int = 3,
                 n_features: int = 8,
                 n_hidden_layers: int = 3,
                 seed: int = 42):
        self.net = LocalFCNN(d_in=2, d_out=2,
                             kernel_size=kernel_size,
                             n_features=n_features,
                             n_hidden_layers=n_hidden_layers,
                             seed=seed)

    def __call__(self, u: np.ndarray, v: np.ndarray) -> tuple:
        """
        Returns
        -------
        body_force : (ny, nx, 2) or staggered representation
        nu_eff     : None
        """
        x = self._build_input(u, v)           # (2, ny, nx)
        force = self.net.forward(x)           # (2, ny, nx) or (1,2,ny,nx)
        if force.ndim == 4:
            force = force[0]                  # → (2, ny, nx)

        # Return as (ny, nx, 2) for the solver
        body_force = np.transpose(force, (1, 2, 0))   # (ny, nx, 2)
        return body_force, None

    def _build_input(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        uc = 0.5 * (u[:, :-1] + u[:, 1:])
        vc = 0.5 * (v[:-1, :] + v[1:, :])
        return np.stack([uc, vc], axis=0)

    def param_count(self) -> int:
        return self.net.param_count()


# ---------------------------------------------------------------------------
# Wrapper that applies BOTH corrections simultaneously (ablation study)
# ---------------------------------------------------------------------------

class CombinedCorrectionModel:
    """
    Applies both effective viscosity and residual force corrections.
    Useful for ablation studies comparing individual vs. combined effects.
    """

    def __init__(self, nu0: float = 1e-3, **kwargs):
        self.visc_model = EffectiveViscosityModel(nu0=nu0, **kwargs)
        self.force_model = ResidualForceModel(**kwargs)

    def __call__(self, u: np.ndarray, v: np.ndarray) -> tuple:
        _, nu_eff = self.visc_model(u, v)
        body_force, _ = self.force_model(u, v)
        return body_force, nu_eff

    def param_count(self) -> int:
        return self.visc_model.param_count() + self.force_model.param_count()
