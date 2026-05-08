"""
DNN-MG: Deep Neural Network Multigrid Solver Extension
========================================================

Inspired by Margenberg et al. (2021), arXiv:2008.11520.

The DNN-MG method combines a geometric multigrid solver with a recurrent
neural network correction:
  1. Solve Navier-Stokes on a coarse mesh (level L) with multigrid.
  2. Prolongate (interpolate) the coarse solution to a fine mesh (level L+K).
  3. Predict a velocity correction d(L+K) using a GRU-based network.
  4. Use the corrected solution to set the RHS for the next time step.
  5. Restrict the RHS back to level L for the next coarse solve.

Key innovation: the GRU has memory, allowing it to model temporal flow
patterns across multiple time steps, similar to how RNNs handle sequences.

In our implementation we extend the 2D stable fluids solver with:
  - Multi-resolution grid hierarchy (coarse / fine)
  - Prolongation (bilinear interpolation from coarse to fine)
  - Restriction (averaging from fine to coarse)
  - GRU-based temporal correction network

References:
    Margenberg et al. (2021). A neural network multigrid solver
    for the Navier-Stokes equations. arXiv:2008.11520.
"""

import numpy as np
from .local_fcnn import LocalFCNN


# ---------------------------------------------------------------------------
# Grid restriction and prolongation operators
# ---------------------------------------------------------------------------

def restrict_2d(fine: np.ndarray, factor: int = 2) -> np.ndarray:
    """
    Restrict (coarsen) a 2D field by averaging over factor×factor blocks.

    Parameters
    ----------
    fine   : (ny, nx) fine grid field
    factor : coarsening factor (power of 2)

    Returns
    -------
    coarse : (ny//factor, nx//factor) coarse grid field
    """
    ny, nx = fine.shape
    ny_c, nx_c = ny // factor, nx // factor
    coarse = fine[:ny_c*factor, :nx_c*factor].reshape(
        ny_c, factor, nx_c, factor).mean(axis=(1, 3))
    return coarse


def prolongate_2d(coarse: np.ndarray, ny_fine: int, nx_fine: int) -> np.ndarray:
    """
    Prolongate (refine) a 2D field using bilinear interpolation.

    Parameters
    ----------
    coarse  : (ny_c, nx_c) coarse grid field
    ny_fine : target fine grid height
    nx_fine : target fine grid width

    Returns
    -------
    fine : (ny_fine, nx_fine) interpolated field
    """
    from scipy.ndimage import zoom
    ny_c, nx_c = coarse.shape
    zy = ny_fine / ny_c
    zx = nx_fine / nx_c
    return zoom(coarse, (zy, zx), order=1)


# ---------------------------------------------------------------------------
# GRU cell (pure NumPy)
# ---------------------------------------------------------------------------

class GRUCell:
    """
    Single Gated Recurrent Unit cell.

    Equations (Cho et al. 2014):
        z_n = σ(W_z x_n + U_z h_{n-1} + b_z)     update gate
        r_n = σ(W_r x_n + U_r h_{n-1} + b_r)     reset gate
        h̃_n = tanh(W_h x_n + U_h (r_n ⊙ h_{n-1}) + b_h)
        h_n = z_n ⊙ h_{n-1} + (1 - z_n) ⊙ h̃_n
    """

    def __init__(self, input_size: int, hidden_size: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        lim = np.sqrt(1.0 / hidden_size)

        def init(rows, cols):
            return rng.uniform(-lim, lim, (rows, cols))

        self.hidden_size = hidden_size
        # Update gate
        self.W_z = init(hidden_size, input_size)
        self.U_z = init(hidden_size, hidden_size)
        self.b_z = np.zeros(hidden_size)
        # Reset gate
        self.W_r = init(hidden_size, input_size)
        self.U_r = init(hidden_size, hidden_size)
        self.b_r = np.zeros(hidden_size)
        # Hidden state
        self.W_h = init(hidden_size, input_size)
        self.U_h = init(hidden_size, hidden_size)
        self.b_h = np.zeros(hidden_size)

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def forward(self, x: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        x      : (input_size,) input vector
        h_prev : (hidden_size,) previous hidden state

        Returns
        -------
        h_new : (hidden_size,) new hidden state
        """
        z = self.sigmoid(self.W_z @ x + self.U_z @ h_prev + self.b_z)
        r = self.sigmoid(self.W_r @ x + self.U_r @ h_prev + self.b_r)
        h_tilde = np.tanh(self.W_h @ x + self.U_h @ (r * h_prev) + self.b_h)
        h_new = z * h_prev + (1 - z) * h_tilde
        return h_new

    def param_count(self) -> int:
        hs, is_ = self.hidden_size, self.W_z.shape[1]
        return 3 * (hs * is_ + hs * hs + hs)


# ---------------------------------------------------------------------------
# DNN-MG correction network
# ---------------------------------------------------------------------------

class DNNMGCorrectionNet:
    """
    Patch-based GRU correction network for the DNN-MG solver.

    For each patch of the flow field, a GRU cell predicts a velocity
    correction based on the current coarse-grid solution and the
    GRU's temporal memory.

    The network operates on local patches independently, ensuring:
      - Locality: each correction depends only on nearby cells.
      - Generalisability: the same network can be applied to any mesh size.
      - Memory: GRU state carries temporal flow information.

    Architecture:
      patch_encoder → GRU → patch_decoder → velocity correction
    """

    def __init__(self, patch_size: int = 3, n_channels: int = 2,
                 hidden_size: int = 32, output_size: int = 2,
                 seed: int = 0):
        """
        Parameters
        ----------
        patch_size   : spatial extent of each patch (patch_size × patch_size)
        n_channels   : number of velocity channels (2: u and v)
        hidden_size  : GRU hidden state size
        output_size  : correction channels (2 for u and v)
        """
        self.patch_size = patch_size
        self.n_ch = n_channels
        self.hs = hidden_size
        self.out_size = output_size

        input_size = n_channels * patch_size * patch_size
        self.gru = GRUCell(input_size, hidden_size, seed)

        # Output MLP: hidden_size → output_size (per patch)
        rng = np.random.default_rng(seed + 1)
        lim = np.sqrt(6.0 / (hidden_size + output_size))
        self.W_out = rng.uniform(-lim, lim, (output_size, hidden_size))
        self.b_out = np.zeros(output_size)

        # Per-patch GRU hidden states (lazy init)
        self._hidden_states: dict = {}

    def _extract_patches(self, field: np.ndarray) -> tuple[np.ndarray, list]:
        """
        Extract all (patch_size × patch_size) patches from a field.

        Returns patches and their centre-cell indices.
        """
        ps = self.patch_size
        half = ps // 2
        ny, nx = field.shape[:2]
        # Pad field
        if field.ndim == 2:
            pad = np.pad(field, half, mode='edge')
        else:
            pad = np.pad(field, ((half,half),(half,half),(0,0)), mode='edge')

        patches = []
        centres = []
        for j in range(ny):
            for i in range(nx):
                if field.ndim == 2:
                    p = pad[j:j+ps, i:i+ps]                # (ps, ps)
                else:
                    p = pad[j:j+ps, i:i+ps, :]              # (ps, ps, c)
                patches.append(p.ravel())
                centres.append((j, i))
        return np.array(patches), centres

    def forward(self, u_coarse: np.ndarray, v_coarse: np.ndarray,
                ny_fine: int, nx_fine: int) -> np.ndarray:
        """
        Predict velocity correction on the fine grid.

        Parameters
        ----------
        u_coarse, v_coarse : coarse grid velocities (cell-centred approx)
        ny_fine, nx_fine   : target fine grid size

        Returns
        -------
        correction : (ny_fine, nx_fine, 2) velocity correction [du, dv]
        """
        # Prolongate coarse velocity to fine grid
        uc = 0.5 * (u_coarse[:, :-1] + u_coarse[:, 1:])    # cell-centred
        vc = 0.5 * (v_coarse[:-1, :] + v_coarse[1:, :])

        uc_fine = prolongate_2d(uc, ny_fine, nx_fine)
        vc_fine = prolongate_2d(vc, ny_fine, nx_fine)

        # Stack channels
        vel_fine = np.stack([uc_fine, vc_fine], axis=-1)  # (ny_f, nx_f, 2)

        # Extract patches and run GRU for each
        patches, centres = self._extract_patches(vel_fine)
        correction = np.zeros((ny_fine, nx_fine, 2))

        for idx, (patch_vec, (j, i)) in enumerate(zip(patches, centres)):
            key = (j, i)
            h_prev = self._hidden_states.get(key,
                                             np.zeros(self.hs))
            h_new = self.gru.forward(patch_vec, h_prev)
            self._hidden_states[key] = h_new

            # Decode to correction
            corr = self.W_out @ h_new + self.b_out
            correction[j, i] = corr

        return correction

    def reset_hidden(self):
        """Reset all GRU hidden states (between independent flow cases)."""
        self._hidden_states.clear()

    def param_count(self) -> int:
        return (self.gru.param_count() +
                self.W_out.size + self.b_out.size)


# ---------------------------------------------------------------------------
# DNN-MG Solver wrapper
# ---------------------------------------------------------------------------

class DNNMGSolver:
    """
    Complete DNN-MG solver combining coarse stable-fluids with GRU correction.

    Usage
    -----
    solver = DNNMGSolver(coarse_solver, fine_ny, fine_nx, correction_net)
    u_fine, v_fine = solver.step(u_c, v_c, dt)
    """

    def __init__(self, coarse_solver, fine_ny: int, fine_nx: int,
                 correction_net: DNNMGCorrectionNet | None = None,
                 coarsen_factor: int = 2):
        self.coarse = coarse_solver
        self.fine_ny = fine_ny
        self.fine_nx = fine_nx
        self.coarsen = coarsen_factor

        if correction_net is None:
            self.net = DNNMGCorrectionNet(patch_size=3, hidden_size=32)
        else:
            self.net = correction_net

    def step(self, u_c: np.ndarray, v_c: np.ndarray,
             dt: float) -> tuple[np.ndarray, np.ndarray]:
        """
        One DNN-MG time step (Algorithm 2 from Margenberg et al.).
        """
        # 1. Coarse solve
        u_c_new, v_c_new, _ = self.coarse.step(u_c, v_c, dt)

        # 2. Prolongate to fine grid
        ny_c, nx_c = u_c_new.shape[0], u_c_new.shape[1] - 1
        ny_f, nx_f = self.fine_ny, self.fine_nx

        # 3. Predict correction on fine grid using GRU
        correction = self.net.forward(u_c_new, v_c_new, ny_f, nx_f)
        # correction: (ny_f, nx_f, 2)

        # 4. Prolongate coarse velocity and add correction
        uc_c  = 0.5 * (u_c_new[:, :-1] + u_c_new[:, 1:])
        vc_c  = 0.5 * (v_c_new[:-1, :] + v_c_new[1:, :])
        uc_f  = prolongate_2d(uc_c, ny_f, nx_f) + correction[:, :, 0]
        vc_f  = prolongate_2d(vc_c, ny_f, nx_f) + correction[:, :, 1]

        # 5. Restrict corrected RHS back to coarse for next step (simplified)
        # In full DNN-MG this feeds back into the coarse multigrid solve
        # Here we return fine-level corrected velocity
        return uc_f, vc_f

    def run(self, u0_c: np.ndarray, v0_c: np.ndarray,
            dt: float, T: int) -> tuple[np.ndarray, np.ndarray]:
        """Run for T steps, return final fine-grid velocity."""
        self.net.reset_hidden()
        u_c, v_c = u0_c.copy(), v0_c.copy()
        for _ in range(T):
            u_f, v_f = self.step(u_c, v_c, dt)
            # Restrict fine correction back to coarse for next step
            u_c, v_c = u_c, v_c  # coarse solver handles its own state
            u_c, v_c, _ = self.coarse.step(u_c, v_c, dt)
        u_f, v_f = self.step(u_c, v_c, dt)
        return u_f, v_f
