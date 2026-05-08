# ML-CFD Accelerator

A pure-NumPy/SciPy reference implementation of machine-learning–accelerated computational fluid dynamics, based on three research papers:

| # | Paper | Method |
|---|-------|--------|
| 1 | TUM DI-Lab 2021 — *ML Accelerators for 3D Physics Simulations* | Solver-in-the-loop correction models for 2D incompressible Navier-Stokes |
| 2 | Bar-Sinai et al., PNAS 2019 — *Learning data-driven discretizations for PDEs* | Learned finite-volume coefficients for 1D Burgers / KdV / KS |
| 3 | Margenberg et al., arXiv:2008.11520 — *DNN-MG* | GRU correction network inside a geometric multigrid solver |

Everything runs on **NumPy + SciPy** only — no PyTorch, no JAX, no TensorFlow.  All backpropagation is implemented by hand, making the code a complete, transparent reference.

---

## Project structure

```
ml-cfd-accelerator/
├── src/
│   ├── solvers/
│   │   └── stable_fluids.py        2D MAC-grid Navier-Stokes (Stable Fluids)
│   ├── models/
│   │   ├── local_fcnn.py           LocalFCNN with pure-NumPy backprop + Adam
│   │   ├── correction_models.py    EffectiveViscosity / ResidualForce / Combined
│   │   ├── data_driven_disc.py     Bar-Sinai DDD for 1D PDEs (Burgers, KS)
│   │   └── dnn_mg.py               GRU cell + DNN-MG multigrid solver
│   ├── data/
│   │   └── wls_interpolation.py    WLS interpolation (unstructured → structured)
│   ├── training/
│   │   └── pipeline.py             Solver-in-the-loop training pipeline
│   └── utils/
│       └── visualization.py        Matplotlib plotting utilities
├── scripts/
│   ├── demo_burgers.py             DDD experiment (Bar-Sinai §3)
│   └── demo_nozzle.py              ML-corrected nozzle flow (TUM §7)
├── configs/
│   └── default.yaml                All hyperparameters in one place
├── run_tests.py                    41 unit tests (stdlib unittest, no pytest needed)
└── setup.py
```

---

## Quick start

```bash
# No installation needed — just run from the repo root:

# Run all 41 tests
python run_tests.py

# Burgers DDD demo (saves outputs/burgers_comparison.png)
python scripts/demo_burgers.py

# Nozzle flow with effective-viscosity correction (saves outputs/nozzle_flow.png)
python scripts/demo_nozzle.py --model eff_visc --steps 200

# Nozzle flow with residual-force correction
python scripts/demo_nozzle.py --model residual --steps 200

# Larger grid
python scripts/demo_nozzle.py --nx 128 --ny 64 --steps 400
```

Install as a package (optional):

```bash
pip install -e .
```

---

## Methods

### 1 · Stable Fluids solver (`src/solvers/stable_fluids.py`)

A 2D incompressible Navier-Stokes solver on a **MAC (staggered) grid**:

- **u** lives on horizontal faces: shape `(ny, nx+1)`
- **v** lives on vertical faces: shape `(ny+1, nx)`
- **p** lives at cell centres: shape `(ny, nx)`

Each time-step follows the standard operator-split sequence:

```
1. Apply body force (f_θ from ResidualForce model, or external)
2. Semi-Lagrangian advection  (unconditionally stable)
3. Explicit diffusion  with spatially varying ν_θ (EffectiveViscosity model)
4. Pressure projection  ∇²p = ∇·u*, subtract ∇p  (sparse Poisson solve)
5. Enforce boundary conditions  (inflow left, outflow right, no-slip top/bottom)
6. Zero obstacle cells
```

The solver matches the physical setup in TUM DI-Lab §5.3: Δx = 1 mm, Δt = 10⁻⁴ s, T = 500 steps to steady state.

### 2 · LocalFCNN (`src/models/local_fcnn.py`)

The architecture from TUM §6.1:

```
Input (2, ny, nx)        # [u_c, v_c] at cell centres
  │
  ▼ Conv2D(k×k, C_in→C)  # captures local spatial neighbourhood
  ▼ ReLU
  ▼ [Conv2D(1×1, C→C)    # pointwise MLP layers (N-1 times)
     ReLU] × (N-1)
  ▼ Conv2D(1×1, C→C_out) # output projection (no activation)
Output (C_out, ny, nx)
```

Equivalent to a **sliding MLP** with shared weights: enforces translation invariance and locality.  Pure-NumPy forward + backward with **Adam** optimizer (layer-wise gradient clipping, TUM §9).

### 3 · Correction models (`src/models/correction_models.py`)

Two physics-inspired correction strategies (TUM §3.3):

| Model | Output | Effect |
|-------|--------|--------|
| `EffectiveViscosityModel` | `ν_θ(x)` scalar field | Augments molecular viscosity: `ν_eff = ν₀ + ν_θ` |
| `ResidualForceModel` | `f_θ(x)` 2-channel field | Additive body force: `f_eff = f₀ + f_θ` |
| `CombinedCorrectionModel` | both | Both corrections simultaneously |

Both models wrap a `LocalFCNN` and feed cell-centred `[u_c, v_c]` as input.

### 4 · Solver-in-the-loop training (`src/training/pipeline.py`)

Training minimises the MSE between the corrected simulation and a high-fidelity reference **after T time-steps** (TUM Eq. 11):

```
L(θ) = ‖ Φ_T(u₀; θ) − u_target ‖²
```

Gradients flow through the solver via **surrogate backpropagation**: at each step the correction model's output Jacobian is approximated as `∂v_new/∂f_θ ≈ dt · I` (force model) or `∂v_new/∂ν_θ ≈ dt · Δu` (viscosity model). Curriculum learning gradually increases T from 5 → 50 steps.

> **Note**: Full differentiability through the Poisson solve requires sparse matrix differentiation (not implemented in NumPy). The surrogate gradient approximation follows the approach in TUM §6.2.1.

### 5 · Data-driven discretization (`src/models/data_driven_disc.py`)

Bar-Sinai et al.'s approach: learn **optimised finite-volume stencil coefficients** c_l, c_r from high-resolution training data.  The learned flux is:

```
J_learned(u_i) = Σ_k c_k · u_{i+k}        (pseudolinear)
```

where c_k depends on the local state `u_{i-w:i+w}`.  Training minimises `‖ dv/dt_learned − dv/dt_highres ‖²` on downsampled snapshots.

Implementations provided for:
- **Burgers equation**: `∂u/∂t + ∂(u²/2)/∂x = η ∂²u/∂x²` with Godunov flux
- **Kuramoto-Sivashinsky**: `∂u/∂t + u ∂u/∂x + ∂²u/∂x² + ∂⁴u/∂x⁴ = 0` (pseudo-spectral ETD1)

### 6 · DNN-MG (`src/models/dnn_mg.py`)

Margenberg et al.'s hybrid scheme: a geometric **V-cycle multigrid** solver with a **GRU correction network** at the fine level.

```
Fine grid u_h
  │  restrict
  ▼
Coarse grid solve  (sparse linear solver)
  │  prolongate
  ▼
Fine grid correction  ← GRU network (patch-based, hidden state carries temporal memory)
  │
  ▼
Corrected u_h
```

The GRU hidden state persists across time-steps, allowing the network to learn temporal flow patterns that a stateless MLP cannot.

### 7 · WLS interpolation (`src/data/wls_interpolation.py`)

Weighted least-squares (WLS) interpolation for mapping STAR-CCM+ unstructured CFD data to the structured MAC grid (TUM §4.2, Appendix E):

- Gaussian weights: `w(d) = exp(−d²/σ²)`
- Polynomial basis up to degree 2: `[1, x, y, x², xy, y²]`
- Uses `scipy.spatial.cKDTree` for fast k-NN queries
- Optimal parameters from grid search: `σ=1.0, degree=2` (TUM Appendix E)

---

## Test suite

```bash
python run_tests.py        # runs all 41 tests with stdlib unittest
```

```
TestSolver           (9)   — shapes, BCs, divergence-free, obstacle enforcement
TestLocalFCNN        (7)   — forward, backward, numerical gradient check, Adam
TestCorrectionModels (5)   — output shapes, positivity, solver integration
TestDataDrivenDisc   (4)   — Burgers step, DDD forward/train, KS simulation
TestWLS              (4)   — constant field, linear field, poly basis, nozzle geom
TestPipeline         (4)   — one epoch, evaluate, MSE loss with/without mask
TestDNNMG            (6)   — restrict, prolongate, GRU forward/memory, net shape, reset
TestIntegration      (2)   — 10-step end-to-end with both model types
```

---

## Configuration

All hyperparameters live in `configs/default.yaml`.  Key values (matching TUM §5):

```yaml
solver:
  dx: 0.001        # 1 mm grid
  dt: 1.0e-4       # time step
  T_steps: 500     # steps to steady state
  inflow_velocities: [0.625, 1.25, 1.875, 2.5]   # m/s

model:
  kernel_size: 3
  n_features: 32
  n_hidden_layers: 3

training:
  rollout_steps: 10        # curriculum start
  learning_rate: 1.0e-4
  gradient_clip: 1.0
```

---

## Known limitations

1. **No full differentiability**: The sparse Poisson solve inside the projector is not differentiated. Surrogate gradients are used instead (TUM §6.2.1).  For full differentiability, replace with a differentiable pressure solver (e.g. using JAX's `jax.scipy.sparse.linalg.cg`).

2. **Exploding gradients at long rollouts**: Training with T ≥ 50 steps causes gradient overflow without aggressive clipping (TUM §7.3). The curriculum schedule mitigates this.

3. **2D only**: The TUM dataset uses STAR-CCM+ 3D simulations downsampled to 2D cross-sections. A true 3D implementation would require a 3D staggered grid and significantly more memory.

4. **No actual STAR-CCM+ data**: The dataset used in TUM (5,005 nozzle geometries × 4 inlet velocities) is proprietary Siemens data. The WLS interpolation code is complete and correct, but must be driven with your own CFD data.

---

## References

```
[1] TUM DI-Lab (2021). Machine Learning Accelerators for 3D Physics Simulations.
    Technical report, Department of Informatics, TU Munich.

[2] Bar-Sinai, Y., Hoyer, S., Hickey, J., & Brenner, M. P. (2019).
    Learning data-driven discretizations for partial differential equations.
    Proceedings of the National Academy of Sciences, 116(31), 15344–15349.
    https://doi.org/10.1073/pnas.1814058116

[3] Margenberg, N., Hartmann, D., Lessig, C., & Richter, T. (2020).
    A neural network multigrid solver for the Navier-Stokes equations.
    arXiv:2008.11520. https://arxiv.org/abs/2008.11520

[4] Stam, J. (1999). Stable fluids.
    Proceedings of SIGGRAPH, 121–128.
    https://doi.org/10.1145/311535.311548
```
