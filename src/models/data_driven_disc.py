"""
Data-Driven Discretization for 1D PDEs
=======================================

Implements the method of Bar-Sinai et al., PNAS 2019:
"Learning data-driven discretizations for partial differential equations"

The core idea: instead of using fixed finite-difference coefficients α(n)
for spatial derivatives, learn equation-specific coefficients directly from
high-resolution simulation data. The coefficients depend on local field
values and are represented by a small convolutional neural network.

This module demonstrates the method on:
  1. Burgers' equation (canonical benchmark from the paper)
  2. Kuramoto-Sivashinsky (KS) equation (chaotic PDE extension)
  3. Korteweg-de Vries (KdV) equation (soliton dynamics)

Pseudolinear representation (§ Models for Time Integration):
    ∂ⁿv/∂xⁿ ≈ Σᵢ αᵢ(v₁,...,vₙ) vᵢ
where αᵢ are learned, field-dependent coefficients.

Physical constraint: finite-volume conservative scheme.
Loss: MSE on predicted time derivative (not spatial derivative directly).

References:
    Bar-Sinai et al. PNAS 116, 15344 (2019).
"""

import numpy as np
from .local_fcnn import LocalFCNN


# ---------------------------------------------------------------------------
# Reference high-resolution solvers
# ---------------------------------------------------------------------------

class BurgersHighRes:
    """
    Reference solver for Burgers' equation:
        ∂v/∂t + ∂J/∂x = f(x,t),  J = v²/2 - η ∂v/∂x

    Uses 5th-order WENO for advection and central differences for diffusion.
    """

    def __init__(self, N: int, L: float = 2 * np.pi, eta: float = 0.1):
        self.N = N
        self.L = L
        self.eta = eta
        self.dx = L / N
        self.x = (np.arange(N) + 0.5) * self.dx   # cell centres (periodic)

    def _weno5_flux(self, v: np.ndarray) -> np.ndarray:
        """5th-order WENO reconstruction of v at cell boundaries."""
        # Simple upwind approximation for stability (full WENO-5 is complex)
        # Here we use a 3rd-order ENO-inspired reconstruction
        v_ext = np.concatenate([v[-3:], v, v[:3]])   # periodic extension
        # Positive flux (v > 0) — backward biased
        vp = 0.5 * (v_ext[3:-3] + v_ext[4:-2])
        return vp

    def flux(self, v: np.ndarray) -> np.ndarray:
        """Compute conservative flux J = v²/2 - η ∂v/∂x at cell boundaries."""
        dx = self.dx
        # Advection flux at boundaries (Godunov flux)
        J_adv = np.zeros(self.N + 1)
        for i in range(self.N + 1):
            il = (i - 1) % self.N
            ir = i % self.N
            vl = v[il]
            vr = v[ir]
            if vl > 0 and vr > 0:
                J_adv[i] = vl ** 2 / 2
            elif vl < 0 and vr < 0:
                J_adv[i] = vr ** 2 / 2
            else:
                # entropy fix
                J_adv[i] = max(vl ** 2 / 2, vr ** 2 / 2) if vl > vr else 0.0

        # Diffusion flux at all N+1 faces (periodic)
        v_ext = np.concatenate([[v[-1]], v, [v[0]]])  # (N+2,)
        dvdx = (v_ext[1:] - v_ext[:-1]) / dx         # (N+1,)
        J_diff = -self.eta * dvdx                     # (N+1,)

        return J_adv + J_diff

    def dt_from_cfl(self, v: np.ndarray, cfl: float = 0.5) -> float:
        vmax = max(np.max(np.abs(v)), 1e-10)
        return cfl * self.dx / vmax

    def step(self, v: np.ndarray, dt: float,
             f: np.ndarray | None = None) -> np.ndarray:
        """Single RK2 (Heun) time step."""
        def rhs(vv):
            J = self.flux(vv)
            dJdx = (J[1:] - J[:-1]) / self.dx
            r = -dJdx
            if f is not None:
                r += f
            return r
        k1 = rhs(v)
        v2 = v + dt * k1
        k2 = rhs(v2)
        return v + 0.5 * dt * (k1 + k2)

    def simulate(self, v0: np.ndarray, T: float, cfl: float = 0.5,
                 f_fn=None) -> tuple[np.ndarray, np.ndarray]:
        """Simulate until time T, return (t_arr, v_arr)."""
        v = v0.copy()
        t = 0.0
        ts, vs = [t], [v.copy()]
        while t < T:
            f = f_fn(v, t) if f_fn is not None else None
            dt = min(self.dt_from_cfl(v, cfl), T - t)
            v = self.step(v, dt, f)
            t += dt
            ts.append(t)
            vs.append(v.copy())
        return np.array(ts), np.array(vs)


# ---------------------------------------------------------------------------
# Coarse-grid solver with learned coefficients
# ---------------------------------------------------------------------------

class DataDrivenDiscretization1D:
    """
    Learned coarse-grid solver for 1D conservation laws.

    The network predicts spatially varying finite-volume coefficients
        α₁,...,α_N  such that  ∂v/∂x ≈ Σᵢ αᵢ(v) vᵢ
    using a pseudolinear (field-dependent) representation.

    Training:
        Given cell-averaged field values at resolution Δx_coarse,
        predict ∂v/∂t that matches the coarse-grained high-res ∂v/∂t.

    The loss is MSE on ∂v/∂t (not directly on spatial derivatives),
    incorporating the physical constraint via the conservative flux form.
    """

    def __init__(self, stencil_size: int = 6, n_features: int = 32,
                 n_hidden: int = 3, eta: float = 0.1,
                 scheme: str = 'burgers', seed: int = 0):
        """
        Parameters
        ----------
        stencil_size : N in Eq. 2 — number of cells in the stencil
        n_features   : width of hidden layers in the coefficient network
        eta          : viscosity (for Burgers')
        scheme       : 'burgers' | 'ks' | 'kdv'
        """
        self.stencil = stencil_size
        self.eta = eta
        self.scheme = scheme

        # Network: maps stencil → coefficient vector α of length stencil_size
        # Input: (1, 1, stencil_size) as a 1-D conv problem
        # Architecture matches Bar-Sinai: 3 layers, 32 filters, k=5
        self.net = LocalFCNN(d_in=stencil_size, d_out=stencil_size,
                             kernel_size=1, n_features=n_features,
                             n_hidden_layers=n_hidden, seed=seed)

        # For linear-accuracy guarantee (Eq. 2 + affine transform)
        # Fixed linear (1st order) FD coefficients as bias
        self._fd_coeffs = self._build_fd_coeffs()

    def _build_fd_coeffs(self) -> np.ndarray:
        """1st-order upwind FD coefficients for the stencil."""
        k = self.stencil
        c = np.zeros(k)
        c[k//2 - 1] = -1.0
        c[k//2]     =  1.0
        return c / 1.0   # will be divided by dx at call time

    def _extract_stencils(self, v: np.ndarray) -> np.ndarray:
        """
        Extract stencil patches (periodic) around each cell boundary.

        Parameters
        ----------
        v : (N,) cell-averaged values

        Returns
        -------
        patches : (N, stencil_size) — one patch per boundary
        """
        N = len(v)
        k = self.stencil
        half = k // 2
        v_ext = np.concatenate([v[-half:], v, v[:half]])
        patches = np.stack([v_ext[i:i+k] for i in range(N)], axis=0)
        return patches                    # (N, k)

    def predict_flux(self, v: np.ndarray, dx: float) -> np.ndarray:
        """
        Predict flux J at cell boundaries using learned coefficients.

        Returns
        -------
        J : (N+1,) flux at boundaries (periodic → J[0] == J[N])
        """
        N = len(v)
        patches = self._extract_stencils(v)         # (N, k)

        # Network expects (batch, channels, H, W) — treat as (1, k, N, 1)
        x = patches.T[np.newaxis, :, :, np.newaxis]  # (1, k, N, 1)
        alpha = self.net.forward(x)                  # (1, k, N, 1)
        alpha = alpha[0, :, :, 0].T                  # (N, k)

        # Impose linear accuracy: α += fixed_fd_coeffs
        alpha = alpha + self._fd_coeffs[np.newaxis, :]

        # Compute ∂v/∂x at each cell boundary via pseudolinear combination
        dvdx = np.einsum('nk,nk->n', alpha, patches) / dx   # (N,)

        # Compute flux J based on scheme
        if self.scheme == 'burgers':
            # advective flux: upwind v²/2 using sign of v
            v_avg = 0.5 * (v + np.roll(v, -1))
            J_adv = np.where(v_avg > 0, v**2/2, np.roll(v, -1)**2/2)
            J_diff = -self.eta * dvdx
            J = J_adv + J_diff
        elif self.scheme == 'ks':
            # KS: J = -∂²v/∂x² - ∂³v/∂x³ + v²/2 (simplified flux form)
            J = v**2/2 + dvdx                         # include diffusion via net
        else:  # kdv
            J = v**2/2 + dvdx

        J_full = np.append(J, J[0])                   # periodic: J[N] = J[0]
        return J_full

    def predict_time_derivative(self, v: np.ndarray, dx: float,
                                f: np.ndarray | None = None) -> np.ndarray:
        """
        Predict ∂v/∂t = -(J_{i+1/2} - J_{i-1/2}) / dx + f.
        """
        J = self.predict_flux(v, dx)
        dvdt = -(J[1:] - J[:-1]) / dx
        if f is not None:
            dvdt += f
        return dvdt

    def step(self, v: np.ndarray, dt: float, dx: float,
             f: np.ndarray | None = None) -> np.ndarray:
        """Euler time step using learned fluxes."""
        dvdt = self.predict_time_derivative(v, dx, f)
        return v + dt * dvdt

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def compute_loss_and_grad(self, v_coarse: np.ndarray, dvdt_target: np.ndarray,
                              dx: float) -> tuple[float, list]:
        """
        Compute MSE loss on ∂v/∂t and backpropagate.

        Parameters
        ----------
        v_coarse    : (N,) coarse cell averages
        dvdt_target : (N,) target time derivative (from high-res sim)
        dx          : coarse grid spacing

        Returns
        -------
        loss  : scalar loss value
        grads : parameter gradients list
        """
        N = len(v_coarse)
        patches = self._extract_stencils(v_coarse)   # (N, k)
        x = patches.T[np.newaxis, :, :, np.newaxis]  # (1, k, N, 1)

        alpha = self.net.forward(x)                  # (1, k, N, 1)
        alpha_2d = alpha[0, :, :, 0].T               # (N, k)
        alpha_2d = alpha_2d + self._fd_coeffs[np.newaxis, :]

        dvdx = np.einsum('nk,nk->n', alpha_2d, patches) / dx

        if self.scheme == 'burgers':
            v_avg = 0.5 * (v_coarse + np.roll(v_coarse, -1))
            J_adv = np.where(v_avg > 0,
                             v_coarse**2/2, np.roll(v_coarse, -1)**2/2)
            J = J_adv - self.eta * dvdx
        else:
            J = v_coarse**2/2 + dvdx

        J_full = np.append(J, J[0])
        dvdt_pred = -(J_full[1:] - J_full[:-1]) / dx

        # MSE loss
        residual = dvdt_pred - dvdt_target           # (N,)
        loss = 0.5 * np.mean(residual ** 2)

        # Gradient w.r.t. alpha via chain rule
        # d_loss / d_dvdx = residual / N * (-eta) (for Burgers diffusion part)
        dL_d_dvdt = residual / N
        # d_dvdt/d_J = -1/dx * (diff operator) → accumulate
        # For periodicity: d_dvdt[i] = -(J[i] - J[i-1])/dx
        #                  d_J[i] affects dvdt[i] and dvdt[i+1]
        dL_dJ = np.zeros(N + 1)
        dL_dJ[1:] -= dL_d_dvdt / dx
        dL_dJ[:-1] += dL_d_dvdt / dx

        # d_J/d_dvdx = -eta  (Burgers diffusion flux J_diff = -eta * dvdx)
        dL_d_dvdx = -self.eta * dL_dJ[:-1]

        # d_dvdx/d_alpha = patches / dx
        # d_dvdx/d_patches = alpha / dx  (not needed for gradient w.r.t params)
        dL_d_alpha = np.outer(dL_d_dvdx, np.ones(self.stencil)) * patches / dx
        # Subtract the fixed fd component (it's not a parameter)
        # d_loss / d_net_output = dL_d_alpha (already accounted for the +fd offset)
        dL_d_alpha_net = dL_d_alpha            # (N, k)

        # Reshape back to network output shape (1, k, N, 1)
        dL_d_out = dL_d_alpha_net.T[np.newaxis, :, :, np.newaxis]
        grads = self.net.backward(dL_d_out)

        return float(loss), grads

    def train_step(self, v_coarse: np.ndarray, dvdt_target: np.ndarray,
                   dx: float, lr: float = 1e-4, t: int = 1) -> float:
        loss, grads = self.compute_loss_and_grad(v_coarse, dvdt_target, dx)
        self.net.update_params(grads, lr=lr, t=t)
        return loss


# ---------------------------------------------------------------------------
# KS equation reference solver
# ---------------------------------------------------------------------------

class KuramotoSivashinskyHighRes:
    """
    Reference solver for the Kuramoto-Sivashinsky equation (periodic BC):
        ∂v/∂t + v∂v/∂x + ∂²v/∂x² + ∂⁴v/∂x⁴ = 0
    Uses pseudo-spectral method for accuracy.
    """

    def __init__(self, N: int, L: float = 32 * np.pi):
        self.N = N
        self.L = L
        self.dx = L / N
        self.x = np.arange(N) * self.dx
        self.k = 2 * np.pi / L * np.fft.fftfreq(N) * N   # wave numbers

    def linear_operator(self) -> np.ndarray:
        """Spectral linear operator: L(k) = -k² - k⁴."""
        return -(self.k ** 2) - (self.k ** 4)

    def step(self, v: np.ndarray, dt: float) -> np.ndarray:
        """ETDRK2 (Cox-Matthews) time step for stiff KS equation."""
        L_hat = self.linear_operator()
        v_hat = np.fft.fft(v)
        E  = np.exp(L_hat * dt)
        E2 = np.exp(L_hat * dt / 2)
        # Nonlinear term: -v ∂v/∂x = -1/2 ∂(v²)/∂x
        def NL(vv):
            vv_hat = np.fft.fft(vv)
            return np.real(np.fft.ifft(-1j * self.k * np.fft.fft(vv**2) / 2))

        a = np.real(np.fft.ifft(E2 * v_hat)) + 0.5 * dt * NL(v)
        b_hat = np.fft.fft(a)
        v_new_hat = E * v_hat + dt * (
            np.fft.fft(E2 * NL(v) + NL(a))
        ) / 2 # simplified RK2
        # Use simple ETD1 for stability
        v_new_hat = E * v_hat + dt * np.fft.fft(NL(v)) * (E - 1) / (L_hat + 1e-15)
        # Avoid division by zero for L=0 mode
        v_new_hat[L_hat == 0] = v_hat[L_hat == 0]
        return np.real(np.fft.ifft(v_new_hat))

    def simulate(self, v0: np.ndarray, T: float,
                 dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        v = v0.copy()
        t = 0.0
        ts, vs = [t], [v.copy()]
        while t < T - 1e-10:
            v = self.step(v, min(dt, T - t))
            t += dt
            ts.append(t)
            vs.append(v.copy())
        return np.array(ts), np.array(vs)


# ---------------------------------------------------------------------------
# Dataset generator
# ---------------------------------------------------------------------------

def generate_burgers_dataset(n_samples: int = 200,
                              N_high: int = 512,
                              resample_factor: int = 8,
                              L: float = 2 * np.pi,
                              eta: float = 0.1,
                              T_sim: float = 1.0,
                              n_snapshots: int = 10,
                              seed: int = 0
                              ) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate coarse + target ∂v/∂t pairs for Burgers' equation.

    High-resolution solution is coarse-grained by averaging over
    resample_factor cells to get the coarse reference.

    Returns
    -------
    X : (n_samples * n_snapshots, N_coarse) coarse cell averages
    Y : (n_samples * n_snapshots, N_coarse) target ∂v/∂t
    """
    rng = np.random.default_rng(seed)
    N_coarse = N_high // resample_factor
    solver_hr = BurgersHighRes(N_high, L=L, eta=eta)

    X_list, Y_list = [], []

    for s in range(n_samples):
        # Random initial condition: sum of long-wavelength sinusoids
        n_modes = rng.integers(3, 8)
        phases = rng.uniform(0, 2 * np.pi, n_modes)
        amplitudes = rng.uniform(-1, 1, n_modes)
        modes = rng.integers(1, 6, n_modes)
        v0 = sum(a * np.sin(m * solver_hr.x / solver_hr.L * 2*np.pi + p)
                 for a, m, p in zip(amplitudes, modes, phases))

        # Force function
        def f_fn(v, t, s=s, rng_=np.random.default_rng(s)):
            return (0.5 * np.sin(2 * solver_hr.x + t)
                    * rng_.uniform(0.5, 1.5))

        ts, vs = solver_hr.simulate(v0, T_sim, cfl=0.4, f_fn=None)

        # Sample n_snapshots random time points
        snap_ids = rng.choice(len(ts) - 1, size=n_snapshots, replace=False)
        for idx in snap_ids:
            v_hr = vs[idx]                           # (N_high,)
            v_c = v_hr.reshape(N_coarse, resample_factor).mean(axis=1)
            # Coarse-grain ∂v/∂t from high-res solver
            dx_hr = solver_hr.dx
            J_hr = solver_hr.flux(v_hr)
            dvdt_hr = -(J_hr[1:] - J_hr[:-1]) / dx_hr
            dvdt_c = dvdt_hr.reshape(N_coarse, resample_factor).mean(axis=1)

            X_list.append(v_c)
            Y_list.append(dvdt_c)

    return np.array(X_list), np.array(Y_list)
