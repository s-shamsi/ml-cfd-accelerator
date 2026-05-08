"""
Weighted Least Squares (WLS) Interpolation
==========================================

Converts unstructured simulation data (from STAR-CCM+ or similar)
to a structured regular grid required by the differentiable solver.

TUM DI-Lab §4.2 describes this approach:
  For each grid point x̂ in the regular grid, solve a local polynomial
  fitting problem weighted by W(d) = exp(-d²/σ²), where d is the distance
  from x̂ to each unstructured data point.

This is known as Moving Least Squares (MLS) and ensures smooth,
physically consistent interpolation.

Grid search for best σ and polynomial degree is also implemented (§4.2).

Reference:
    TUM DI-Lab 2021, Appendix E.
    Garimella (2017). A Simple Introduction to Moving Least Squares.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import lstsq


# ---------------------------------------------------------------------------
# Polynomial basis vectors
# ---------------------------------------------------------------------------

def poly_basis_2d(x: float, y: float, degree: int) -> np.ndarray:
    """
    Evaluate 2D polynomial basis vector b(x,y) of given degree.

    degree=1: [1, x, y]
    degree=2: [1, x, y, x², xy, y²]
    degree=3: [1, x, y, x², xy, y², x³, x²y, xy², y³]
    """
    basis = []
    for d in range(degree + 1):
        for k in range(d + 1):
            basis.append((x ** (d - k)) * (y ** k))
    return np.array(basis)


def poly_basis_matrix(points: np.ndarray, center: np.ndarray,
                      degree: int) -> np.ndarray:
    """
    Build the basis matrix B for all points, centred at `center`.

    Parameters
    ----------
    points : (n, 2) array of (x, y) coordinates
    center : (2,) reference point for local expansion
    degree : polynomial degree

    Returns
    -------
    B : (n, k) matrix where k = (degree+1)(degree+2)/2
    """
    pts_local = points - center
    rows = [poly_basis_2d(p[0], p[1], degree) for p in pts_local]
    return np.array(rows)


# ---------------------------------------------------------------------------
# WLS at a single point
# ---------------------------------------------------------------------------

def wls_at_point(query_point: np.ndarray,
                 source_points: np.ndarray,
                 source_values: np.ndarray,
                 sigma: float = 1.0,
                 degree: int = 2,
                 n_neighbours: int = 50) -> float:
    """
    Weighted Least Squares fit at a single query point.

    Finds the n_neighbours nearest source points, builds a locally
    weighted polynomial fit, and evaluates it at query_point.

    Parameters
    ----------
    query_point   : (2,) target location
    source_points : (n, 2) unstructured source coordinates
    source_values : (n,) scalar values at source points
    sigma         : Gaussian kernel width (controls localisation)
    degree        : polynomial degree of the fit
    n_neighbours  : number of nearest neighbours to use

    Returns
    -------
    value at query_point
    """
    # Find nearest neighbours
    dists = np.linalg.norm(source_points - query_point, axis=1)
    nn_idx = np.argsort(dists)[:n_neighbours]
    nn_pts = source_points[nn_idx]
    nn_vals = source_values[nn_idx]
    nn_dists = dists[nn_idx]

    # Gaussian weights
    w = np.exp(-(nn_dists ** 2) / (sigma ** 2))

    # Polynomial basis matrix
    B = poly_basis_matrix(nn_pts, query_point, degree)  # (m, k)
    W = np.diag(w)                                       # (m, m)

    # Weighted least squares: min_c ||W(Bc - y)||²
    # Normal equations: (BᵀWB) c = BᵀW y
    BtW = B.T @ W
    A = BtW @ B           # (k, k)
    rhs = BtW @ nn_vals   # (k,)

    try:
        c, _, _, _ = lstsq(A, rhs, cond=None)
    except Exception:
        c = np.zeros(A.shape[1])
        c[0] = np.mean(nn_vals)

    # Evaluate at query_point (local coordinates = 0)
    b0 = poly_basis_2d(0.0, 0.0, degree)
    return float(b0 @ c)


# ---------------------------------------------------------------------------
# WLS on a full structured grid
# ---------------------------------------------------------------------------

def wls_to_grid(source_points: np.ndarray,
                source_values: np.ndarray,
                grid_x: np.ndarray,
                grid_y: np.ndarray,
                sigma: float = 1.0,
                degree: int = 2,
                n_neighbours: int = 50) -> np.ndarray:
    """
    Interpolate unstructured source data onto a structured 2D grid.

    Parameters
    ----------
    source_points : (n, 2) unstructured coordinates in physical units
    source_values : (n,) or (n, d) scalar or vector values
    grid_x        : (ny, nx) x-coordinates of target grid (meshgrid)
    grid_y        : (ny, nx) y-coordinates of target grid
    sigma, degree : WLS hyperparameters
    n_neighbours  : k-NN size for local fit

    Returns
    -------
    grid_values : (ny, nx) or (ny, nx, d) interpolated values
    """
    ny, nx = grid_x.shape
    is_vector = source_values.ndim == 2
    d = source_values.shape[1] if is_vector else 1
    result = np.zeros((ny, nx, d) if is_vector else (ny, nx))

    # KD-tree for fast nearest-neighbour lookup
    tree = cKDTree(source_points)

    for j in range(ny):
        for i in range(nx):
            qpt = np.array([grid_x[j, i], grid_y[j, i]])
            dists, nn_idx = tree.query(qpt, k=min(n_neighbours, len(source_points)))

            if np.isscalar(dists):
                dists = np.array([dists])
                nn_idx = np.array([nn_idx])

            nn_pts = source_points[nn_idx]
            nn_dists = dists

            w = np.exp(-(nn_dists ** 2) / (sigma ** 2))
            B = poly_basis_matrix(nn_pts, qpt, degree)
            W_mat = np.diag(w)
            BtW = B.T @ W_mat
            A_mat = BtW @ B

            if is_vector:
                for ch in range(d):
                    rhs = BtW @ source_values[nn_idx, ch]
                    try:
                        c, _, _, _ = lstsq(A_mat, rhs)
                    except Exception:
                        c = np.zeros(A_mat.shape[1])
                        c[0] = np.mean(source_values[nn_idx, ch])
                    b0 = poly_basis_2d(0.0, 0.0, degree)
                    result[j, i, ch] = float(b0 @ c)
            else:
                rhs = BtW @ source_values[nn_idx]
                try:
                    c, _, _, _ = lstsq(A_mat, rhs)
                except Exception:
                    c = np.zeros(A_mat.shape[1])
                    c[0] = np.mean(source_values[nn_idx])
                b0 = poly_basis_2d(0.0, 0.0, degree)
                result[j, i] = float(b0 @ c)

    return result


# ---------------------------------------------------------------------------
# Hyperparameter search (grid search over σ and degree)
# ---------------------------------------------------------------------------

def wls_grid_search(source_points: np.ndarray,
                    source_values: np.ndarray,
                    test_grid_x: np.ndarray,
                    test_grid_y: np.ndarray,
                    sigmas: list = None,
                    degrees: list = None) -> tuple[float, int, np.ndarray]:
    """
    Find the best (sigma, degree) combination via round-trip MSE.

    The approach used in TUM §4.2:
      1. Interpolate unstructured → structured grid with (σ, degree).
      2. Interpolate back structured → unstructured points.
      3. Compute MSE against original unstructured values.

    Returns
    -------
    best_sigma, best_degree, error_matrix
    """
    if sigmas is None:
        sigmas = [0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]
    if degrees is None:
        degrees = [1, 2, 3, 4]

    error_matrix = np.zeros((len(degrees), len(sigmas)))

    for di, deg in enumerate(degrees):
        for si, sig in enumerate(sigmas):
            # Forward: unstructured → grid
            grid_vals = wls_to_grid(source_points, source_values,
                                    test_grid_x, test_grid_y,
                                    sigma=sig, degree=deg, n_neighbours=30)

            # Backward: grid → original unstructured points
            grid_pts = np.column_stack([test_grid_x.ravel(),
                                        test_grid_y.ravel()])
            grid_vals_flat = grid_vals.ravel()
            recovered = np.array([
                wls_at_point(p, grid_pts, grid_vals_flat,
                             sigma=sig, degree=deg, n_neighbours=30)
                for p in source_points
            ])
            mse = np.mean((recovered - source_values) ** 2)
            error_matrix[di, si] = mse

    best_idx = np.unravel_index(np.argmin(error_matrix), error_matrix.shape)
    best_sigma = sigmas[best_idx[1]]
    best_degree = degrees[best_idx[0]]

    return best_sigma, best_degree, error_matrix


# ---------------------------------------------------------------------------
# Nozzle geometry factory
# ---------------------------------------------------------------------------

def build_nozzle_geometry(nx: int, ny: int, dx: float,
                           B: float, C: float, D: float, E: float,
                           F: float) -> dict:
    """
    Construct nozzle geometry and boundary conditions from design parameters.

    Matches the parametrisation in TUM §4.1 / Table 1:
      A = design ID (not used here)
      B = channel height in mm
      C, D = normalised nozzle widths (top/bottom)
      E    = normalised nozzle x-length
      F    = inflow velocity (m/s)

    Parameters are assumed in mm and m/s.

    Returns a dict with:
      'obstacle_mask' : (ny, nx) bool array
      'inflow_vel'    : float
      'inflow_rows'   : (lo, hi) row slice for inflow
    """
    # Convert geometry params to grid indices
    channel_height = B / (dx * 1000)          # mm → grid cells
    nozzle_len = int(E * nx)                   # fraction of domain length
    nozzle_top = int((0.5 + C / 2) * ny)      # grid row for upper nozzle edge
    nozzle_bot = int((0.5 - D / 2) * ny)      # grid row for lower nozzle edge

    obstacle = np.zeros((ny, nx), dtype=bool)

    # Upper obstacle block
    obstacle[nozzle_top:, :nozzle_len] = True
    # Lower obstacle block
    obstacle[:nozzle_bot, :nozzle_len] = True

    return {
        'obstacle_mask': obstacle,
        'inflow_vel': F,
        'inflow_rows': (nozzle_bot, nozzle_top),
    }
