"""
Differentiable Stable Fluids Solver for 2D incompressible Navier-Stokes.

Based on Stam (1999) "Stable Fluids" and the PhiFlow finite-difference scheme.
This solver uses a staggered MAC grid and supports:
  - Advection via semi-Lagrangian method (method of characteristics)
  - Explicit diffusion (vector Laplacian)
  - Pressure projection (Poisson problem)
  - Gradient computation via forward finite differences for correction training

Reference:
  Stam, J. (1999). Stable fluids. SIGGRAPH.
  TUM DI-Lab report (2021). Machine Learning Accelerators for 3D Physics Simulations.
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def make_staggered_grid(nx: int, ny: int, dx: float = 1.0):
    """
    Return coordinate arrays for a staggered (MAC) grid.

    u-velocities live at   (i+0.5)*dx,  j*dx
    v-velocities live at    i*dx,       (j+0.5)*dx
    pressure lives at       i*dx,        j*dx

    Returns
    -------
    xu, yu  : arrays of shape (ny, nx+1) for u-face centers
    xv, yv  : arrays of shape (ny+1, nx) for v-face centers
    xp, yp  : arrays of shape (ny, nx)   for cell centers
    """
    # pressure / cell centres
    xp = (np.arange(nx) + 0.5) * dx
    yp = (np.arange(ny) + 0.5) * dx
    xp, yp = np.meshgrid(xp, yp)           # (ny, nx)

    # u-face centres (horizontal velocity, between columns)
    xu = np.arange(nx + 1) * dx
    yu = (np.arange(ny) + 0.5) * dx
    xu, yu = np.meshgrid(xu, yu)            # (ny, nx+1)

    # v-face centres (vertical velocity, between rows)
    xv = (np.arange(nx) + 0.5) * dx
    yv = np.arange(ny + 1) * dx
    xv, yv = np.meshgrid(xv, yv)           # (ny+1, nx)

    return (xu, yu), (xv, yv), (xp, yp)


# ---------------------------------------------------------------------------
# Boundary mask helpers
# ---------------------------------------------------------------------------

def make_obstacle_mask(ny: int, nx: int, obstacles: list) -> np.ndarray:
    """
    Create a boolean mask of shape (ny, nx) where True = solid obstacle cell.

    Parameters
    ----------
    obstacles : list of dicts with keys 'x0','x1','y0','y1' (grid-index ranges)
    """
    mask = np.zeros((ny, nx), dtype=bool)
    for obs in obstacles:
        mask[obs['y0']:obs['y1'], obs['x0']:obs['x1']] = True
    return mask


# ---------------------------------------------------------------------------
# Core solver operations
# ---------------------------------------------------------------------------

class StableFluidsSolver:
    """
    2D incompressible Navier-Stokes on a staggered grid.

    State
    -----
    u : np.ndarray, shape (ny, nx+1)   horizontal velocity
    v : np.ndarray, shape (ny+1, nx)   vertical velocity

    The pressure is solved implicitly at each step and not stored.
    """

    def __init__(self, nx: int, ny: int, dx: float,
                 nu: float = 1e-3,
                 obstacle_mask: np.ndarray | None = None,
                 inflow_velocity: float = 1.0,
                 inflow_col_range: tuple = (0, 5),
                 inflow_row_range: tuple = (0, None)):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.nu = nu                         # kinematic viscosity
        self.inflow_vel = inflow_velocity
        self.inflow_col = inflow_col_range   # columns [lo, hi) for inflow
        self.inflow_row = inflow_row_range   # rows    [lo, hi) for inflow

        # Obstacle mask on cell-centre grid (ny, nx)
        if obstacle_mask is None:
            self.obstacle = np.zeros((ny, nx), dtype=bool)
        else:
            self.obstacle = obstacle_mask.astype(bool)

        # Pre-build the Poisson operator for pressure projection
        self._build_poisson_matrix()

        # Initialise fields to zero
        self.u = np.zeros((ny, nx + 1))
        self.v = np.zeros((ny + 1, nx))

        self._apply_boundary_conditions()

    # ------------------------------------------------------------------
    # Boundary conditions
    # ------------------------------------------------------------------

    def _apply_boundary_conditions(self):
        """Enforce wall no-slip, inflow profile, and outflow (zero-gradient)."""
        # Top / bottom walls: no-slip
        self.u[0, :]  = 0.0
        self.u[-1, :] = 0.0
        self.v[0, :]  = 0.0
        self.v[-1, :] = 0.0

        # Inflow at left boundary (u-face column 0)
        lo_r, hi_r = self.inflow_row
        hi_r = hi_r if hi_r is not None else self.ny
        self.u[lo_r:hi_r, 0] = self.inflow_vel

        # Outflow at right boundary: zero-gradient (copy second-to-last)
        self.u[:, -1] = self.u[:, -2]

        # Obstacle cells: zero velocity (handled in step by zeroing after each update)

    # ------------------------------------------------------------------
    # Poisson matrix for pressure projection
    # ------------------------------------------------------------------

    def _build_poisson_matrix(self):
        """
        Assemble the sparse Laplacian matrix  A  for the pressure Poisson problem
            A p = (1/dx) * div(u*)
        using a second-order central difference stencil, with Neumann BC
        on walls and obstacle faces (natural BC for MAC grid).
        """
        N = self.nx * self.ny
        A = lil_matrix((N, N))
        dx2 = self.dx ** 2

        def idx(i, j):
            return j * self.nx + i          # i=column, j=row

        for j in range(self.ny):
            for i in range(self.nx):
                k = idx(i, j)
                diag = 0
                # left
                if i > 0:
                    A[k, idx(i-1, j)] = 1.0 / dx2
                    diag -= 1.0 / dx2
                # right
                if i < self.nx - 1:
                    A[k, idx(i+1, j)] = 1.0 / dx2
                    diag -= 1.0 / dx2
                # bottom
                if j > 0:
                    A[k, idx(i, j-1)] = 1.0 / dx2
                    diag -= 1.0 / dx2
                # top
                if j < self.ny - 1:
                    A[k, idx(i, j+1)] = 1.0 / dx2
                    diag -= 1.0 / dx2

                if diag == 0:
                    diag = -1.0 / dx2       # isolated cell (shouldn't happen)
                A[k, k] = diag

        # Pin pressure at cell (0,0) to remove the null-space
        A[0, :] = 0.0
        A[0, 0] = 1.0

        self._A_poisson = csr_matrix(A)

    # ------------------------------------------------------------------
    # Individual solver steps
    # ------------------------------------------------------------------

    def _advect(self, u: np.ndarray, v: np.ndarray, dt: float):
        """
        Semi-Lagrangian advection (method of characteristics).
        For each face, trace a particle backward by dt and
        interpolate the velocity at the departure point.
        """
        dx = self.dx
        ny, nx = self.ny, self.nx

        # --- Advect u-component (ny × nx+1 grid) ---
        # Bilinear interpolation helper
        def interp2d(field, x_frac, y_frac):
            """Bilinear interpolation. x_frac, y_frac in grid-index coords."""
            ny_f, nx_f = field.shape
            x0 = np.clip(np.floor(x_frac).astype(int), 0, nx_f - 2)
            y0 = np.clip(np.floor(y_frac).astype(int), 0, ny_f - 2)
            x1 = x0 + 1
            y1 = y0 + 1
            ax = np.clip(x_frac - x0, 0, 1)
            ay = np.clip(y_frac - y0, 0, 1)
            return (field[y0, x0] * (1-ax)*(1-ay) +
                    field[y0, x1] *    ax *(1-ay) +
                    field[y1, x0] * (1-ax)*   ay  +
                    field[y1, x1] *    ax *   ay)

        # u-faces: position (j, i+0.5) in cell-index units
        j_u, i_u = np.mgrid[0:ny, 0:nx+1]       # (ny, nx+1)
        j_u = j_u.astype(float)
        i_u = i_u.astype(float)

        # velocity at u-face: u known; v interpolated at u-face
        # v at u-face via averaging neighbours
        v_at_u = 0.25 * (v[:-1, :-1] + v[:-1, 1:] +
                         v[1:, :-1]  + v[1:, 1:])  # (ny, nx); pad edges
        v_at_u_full = np.zeros((ny, nx+1))
        v_at_u_full[:, 1:-1] = v_at_u
        v_at_u_full[:, 0]    = v_at_u_full[:, 1]
        v_at_u_full[:, -1]   = v_at_u_full[:, -2]

        # depart = current - dt/dx * velocity
        xi_u = i_u - (dt / dx) * u
        yi_u = j_u - (dt / dx) * v_at_u_full
        xi_u = np.clip(xi_u, 0, nx)          # u has nx+1 columns → idx 0..nx
        yi_u = np.clip(yi_u, 0, ny - 1)

        # Temporarily pad u for interpolation
        u_pad = np.pad(u, ((0,0),(0,1)), mode='edge')   # (ny, nx+2)
        u_new = interp2d(u_pad, xi_u, yi_u)

        # --- Advect v-component (ny+1 × nx grid) ---
        j_v, i_v = np.mgrid[0:ny+1, 0:nx]
        j_v = j_v.astype(float)
        i_v = i_v.astype(float)

        u_at_v = 0.25 * (u[:-1, :-1] + u[:-1, 1:] +
                         u[1:, :-1]  + u[1:, 1:])   # (ny, nx)
        u_at_v_full = np.zeros((ny+1, nx))
        u_at_v_full[1:-1, :] = u_at_v
        u_at_v_full[0, :]    = u_at_v_full[1, :]
        u_at_v_full[-1, :]   = u_at_v_full[-2, :]

        xi_v = i_v - (dt / dx) * u_at_v_full
        yi_v = j_v - (dt / dx) * v
        xi_v = np.clip(xi_v, 0, nx - 1)
        yi_v = np.clip(yi_v, 0, ny)

        v_pad = np.pad(v, ((0,1),(0,0)), mode='edge')
        v_new = interp2d(v_pad, xi_v, yi_v)

        return u_new, v_new

    def _diffuse(self, u: np.ndarray, v: np.ndarray,
                 dt: float, nu_effective: np.ndarray | None = None):
        """
        Explicit diffusion:  u ← u + dt * nu * Laplacian(u)
        If nu_effective is provided (shape ny,nx cell-centred),
        it is interpolated to faces and used as spatially varying viscosity.
        """
        dx2 = self.dx ** 2

        def laplacian2d(f):
            """Central-difference Laplacian with zero-gradient BC."""
            lp = np.zeros_like(f)
            lp[1:-1, 1:-1] = (f[1:-1, 2:] + f[1:-1, :-2]
                            + f[2:, 1:-1] + f[:-2, 1:-1]
                            - 4 * f[1:-1, 1:-1]) / dx2
            # Neumann on boundary: zero flux ⇒ copy interior
            lp[0, :]  = lp[1, :]
            lp[-1, :] = lp[-2, :]
            lp[:, 0]  = lp[:, 1]
            lp[:, -1] = lp[:, -2]
            return lp

        if nu_effective is None:
            nu_u = self.nu
            nu_v = self.nu
        else:
            # Stability limit for explicit diffusion: nu * dt/dx^2 <= 0.25
            # We don't have dt here, so we cap at 100 * nu (generous upper bound)
            nu_clipped = np.clip(nu_effective, 0.0, 100.0 * self.nu)
            # Interpolate cell-centred nu_eff to u-faces (ny, nx+1)
            nu_u = np.zeros((self.ny, self.nx + 1))
            nu_u[:, 1:-1] = 0.5 * (nu_clipped[:, :-1] + nu_clipped[:, 1:])
            nu_u[:, 0]    = nu_clipped[:, 0]
            nu_u[:, -1]   = nu_clipped[:, -1]
            # v-faces (ny+1, nx)
            nu_v = np.zeros((self.ny + 1, self.nx))
            nu_v[1:-1, :] = 0.5 * (nu_clipped[:-1, :] + nu_clipped[1:, :])
            nu_v[0, :]    = nu_clipped[0, :]
            nu_v[-1, :]   = nu_clipped[-1, :]

        u_new = u + dt * nu_u * laplacian2d(u)
        v_new = v + dt * nu_v * laplacian2d(v)
        return u_new, v_new

    def _project(self, u: np.ndarray, v: np.ndarray):
        """
        Project (u*, v*) onto the space of divergence-free fields.
        Solve  A p = div(u*) / dx  and subtract  grad(p).
        Returns divergence-free (u, v).
        """
        dx = self.dx
        nx, ny = self.nx, self.ny

        # Divergence of u* at cell centres: div(u*) = ∂u/∂x + ∂v/∂y
        div = np.zeros((ny, nx))
        div += (u[:, 1:] - u[:, :-1]) / dx
        div += (v[1:, :] - v[:-1, :]) / dx
        rhs = div.ravel()                    # right-hand side: ∇²p = div(u*)

        # Pin pressure at (0,0)
        rhs[0] = 0.0

        p_flat = spsolve(self._A_poisson, rhs)
        p = p_flat.reshape(ny, nx)

        # Subtract pressure gradient from velocity
        u_new = u.copy()
        v_new = v.copy()
        u_new[:, 1:-1] -= (p[:, 1:] - p[:, :-1]) / dx
        v_new[1:-1, :] -= (p[1:, :] - p[:-1, :]) / dx

        return u_new, v_new, p

    def _apply_obstacles(self, u: np.ndarray, v: np.ndarray):
        """Zero out velocity inside solid obstacle cells."""
        obs = self.obstacle
        # u-face: a face is inside if the cell to its left or right is solid
        u_obs = np.zeros_like(u, dtype=bool)
        u_obs[:, :-1] |= obs
        u_obs[:, 1:]  |= obs
        u[u_obs] = 0.0
        # v-face
        v_obs = np.zeros_like(v, dtype=bool)
        v_obs[:-1, :] |= obs
        v_obs[1:, :]  |= obs
        v[v_obs] = 0.0
        return u, v

    # ------------------------------------------------------------------
    # Public step
    # ------------------------------------------------------------------

    def step(self, u: np.ndarray, v: np.ndarray, dt: float,
             body_force: np.ndarray | None = None,
             nu_effective: np.ndarray | None = None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Advance the velocity field by one time step dt.

        Parameters
        ----------
        u, v          : current velocity components
        dt            : time step size
        body_force    : optional (ny,nx) or (ny,nx,2) external force
        nu_effective  : optional (ny,nx) spatially varying viscosity correction
                        (effective viscosity model from TUM report §3.3)

        Returns
        -------
        u_new, v_new, p : updated velocity and pressure fields
        """
        # 1. Apply body force (residual correction model or external forces)
        u_w1 = u.copy()
        v_w1 = v.copy()
        if body_force is not None:
            if body_force.ndim == 2:
                # (ny, nx) cell-centred scalar → interpolate to u/v faces
                bf_u = np.zeros((self.ny, self.nx + 1))
                bf_u[:, 1:-1] = 0.5 * (body_force[:, :-1] + body_force[:, 1:])
                bf_u[:, 0] = body_force[:, 0]
                bf_u[:, -1] = body_force[:, -1]
                bf_v = np.zeros((self.ny + 1, self.nx))
                bf_v[1:-1, :] = 0.5 * (body_force[:-1, :] + body_force[1:, :])
                bf_v[0, :] = body_force[0, :]
                bf_v[-1, :] = body_force[-1, :]
                u_w1 += dt * bf_u
                v_w1 += dt * bf_v
            else:
                # (ny, nx, 2) cell-centred vector force → interpolate each component to faces
                fx = body_force[..., 0]   # (ny, nx) → u-faces (ny, nx+1)
                fy = body_force[..., 1]   # (ny, nx) → v-faces (ny+1, nx)
                bf_u = np.zeros((self.ny, self.nx + 1))
                bf_u[:, 1:-1] = 0.5 * (fx[:, :-1] + fx[:, 1:])
                bf_u[:, 0] = fx[:, 0];  bf_u[:, -1] = fx[:, -1]
                bf_v = np.zeros((self.ny + 1, self.nx))
                bf_v[1:-1, :] = 0.5 * (fy[:-1, :] + fy[1:, :])
                bf_v[0, :] = fy[0, :];  bf_v[-1, :] = fy[-1, :]
                u_w1 += dt * bf_u
                v_w1 += dt * bf_v

        # 2. Advection
        u_w2, v_w2 = self._advect(u_w1, v_w1, dt)

        # 3. Diffusion (effective viscosity correction applied here)
        u_w3, v_w3 = self._diffuse(u_w2, v_w2, dt, nu_effective)

        # 4. Pressure projection (ensures div-free)
        u_new, v_new, p = self._project(u_w3, v_w3)

        # 5. Boundary conditions
        self._apply_boundary_conditions_to(u_new, v_new)

        # 6. Obstacle enforcement
        u_new, v_new = self._apply_obstacles(u_new, v_new)

        return u_new, v_new, p

    def _apply_boundary_conditions_to(self, u, v):
        """In-place BC enforcement."""
        u[0, :]  = 0.0
        u[-1, :] = 0.0
        v[0, :]  = 0.0
        v[-1, :] = 0.0
        lo_r, hi_r = self.inflow_row
        hi_r = hi_r if hi_r is not None else self.ny
        u[lo_r:hi_r, 0] = self.inflow_vel
        u[:, -1] = u[:, -2]

    def run_to_steady_state(self, dt: float, T: int,
                            correction_fn=None,
                            verbose: bool = False
                            ) -> tuple[np.ndarray, np.ndarray, list]:
        """
        Run the solver for T time steps (or until convergence).

        Parameters
        ----------
        correction_fn : callable(u, v) -> (body_force, nu_eff) or None
                        The learned correction model.

        Returns
        -------
        u_final, v_final, history : list of (step, velocity_change)
        """
        u = self.u.copy()
        v = self.v.copy()
        history = []

        for t in range(T):
            body_force = None
            nu_eff = None
            if correction_fn is not None:
                body_force, nu_eff = correction_fn(u, v)

            u_new, v_new, _ = self.step(u, v, dt, body_force, nu_eff)

            change = float(np.mean(np.abs(u_new - u)) + np.mean(np.abs(v_new - v)))
            history.append((t, change))

            if verbose and t % 100 == 0:
                print(f"  step {t:4d}  |Δu| = {change:.3e}")

            u, v = u_new, v_new

        self.u = u
        self.v = v
        return u, v, history

    def velocity_magnitude(self) -> np.ndarray:
        """Return |v| on cell centres, shape (ny, nx)."""
        uc = 0.5 * (self.u[:, :-1] + self.u[:, 1:])
        vc = 0.5 * (self.v[:-1, :] + self.v[1:, :])
        return np.sqrt(uc**2 + vc**2)

    def divergence(self) -> np.ndarray:
        """Return divergence of current velocity field, shape (ny, nx)."""
        return ((self.u[:, 1:] - self.u[:, :-1]) +
                (self.v[1:, :] - self.v[:-1, :])) / self.dx
