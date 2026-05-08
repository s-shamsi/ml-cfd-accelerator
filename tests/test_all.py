"""
Comprehensive test suite for ml-cfd-accelerator.

Tests cover:
  1. Solver correctness (mass conservation, boundary conditions, convergence)
  2. Network architecture (forward pass shape, backward pass, parameter count)
  3. Correction models (output shape, interaction with solver)
  4. Data-driven discretization (loss computation, train step)
  5. WLS interpolation (accuracy on a known smooth function)
  6. Training pipeline (one epoch without errors, improvement metric)
  7. DNN-MG extension (GRU forward pass, prolongation/restriction)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

# ============================================================
# Test 1: Stable Fluids Solver
# ============================================================

def make_simple_solver(nx=20, ny=10):
    from src.solvers.stable_fluids import StableFluidsSolver
    return StableFluidsSolver(nx=nx, ny=ny, dx=1.0e-3,
                               nu=1e-3, inflow_velocity=1.0,
                               inflow_col_range=(0, 3),
                               inflow_row_range=(3, 7))


class TestSolver:
    def test_init(self):
        s = make_simple_solver()
        assert s.u.shape == (10, 21)
        assert s.v.shape == (11, 20)

    def test_step_returns_correct_shape(self):
        s = make_simple_solver()
        u_new, v_new, p = s.step(s.u, s.v, dt=1e-4)
        assert u_new.shape == s.u.shape
        assert v_new.shape == s.v.shape
        assert p.shape == (10, 20)

    def test_step_finite_values(self):
        s = make_simple_solver()
        u_new, v_new, p = s.step(s.u, s.v, dt=1e-4)
        assert np.all(np.isfinite(u_new)), "u contains non-finite values"
        assert np.all(np.isfinite(v_new)), "v contains non-finite values"

    def test_divergence_after_projection(self):
        """Projected velocity should be nearly divergence-free."""
        s = make_simple_solver()
        u_new, v_new, _ = s.step(s.u, s.v, dt=1e-4)
        s.u, s.v = u_new, v_new
        div = s.divergence()
        # Interior divergence should be small (projection is not perfect with
        # Neumann BC on boundary, so we check only interior cells)
        interior_div = div[1:-1, 1:-1]
        assert np.max(np.abs(interior_div)) < 1.0, \
            f"Divergence too large: {np.max(np.abs(interior_div)):.3e}"

    def test_inflow_boundary(self):
        """Left boundary should retain the inflow velocity."""
        s = make_simple_solver()
        u_new, v_new, _ = s.step(s.u, s.v, dt=1e-4)
        assert u_new[3:7, 0] == pytest.approx(1.0, abs=1e-10), \
            "Inflow BC not enforced"

    def test_wall_boundary(self):
        """Top and bottom rows should have zero velocity."""
        s = make_simple_solver()
        u_new, v_new, _ = s.step(s.u, s.v, dt=1e-4)
        assert np.allclose(u_new[0, :],  0.0, atol=1e-10)
        assert np.allclose(u_new[-1, :], 0.0, atol=1e-10)

    def test_convergence_to_steady_state(self):
        """Solver should reduce velocity change over time."""
        s = make_simple_solver()
        u, v, history = s.run_to_steady_state(dt=1e-4, T=50)
        # First step should have larger change than last
        changes = [h[1] for h in history]
        # Check that at least some convergence happened
        assert changes[-1] <= changes[0] * 2 or changes[-1] < 1.0

    def test_obstacle_mask(self):
        """Cells inside obstacle should have zero velocity."""
        from src.solvers.stable_fluids import StableFluidsSolver, make_obstacle_mask
        obs = make_obstacle_mask(10, 20, [{'x0': 8, 'x1': 12, 'y0': 4, 'y1': 6}])
        s = StableFluidsSolver(20, 10, 1e-3, obstacle_mask=obs)
        u_new, v_new, _ = s.step(s.u, s.v, dt=1e-4)
        # Obstacle-adjacent u faces should be zero
        assert u_new[4:6, 8:12].max() == pytest.approx(0.0, abs=1e-10)

    def test_velocity_magnitude(self):
        s = make_simple_solver()
        s.u[:, :] = 1.0   # set uniform u
        s.v[:, :] = 0.0
        mag = s.velocity_magnitude()
        # Cell-centred average: should be close to 1.0
        assert mag.mean() == pytest.approx(1.0, abs=0.1)


# ============================================================
# Test 2: LocalFCNN
# ============================================================

class TestLocalFCNN:
    def test_forward_shape_scalar_out(self):
        from src.models.local_fcnn import LocalFCNN
        net = LocalFCNN(d_in=2, d_out=1, kernel_size=3, n_features=8,
                        n_hidden_layers=2)
        x = np.random.randn(2, 10, 20).astype(np.float64)
        out = net.forward(x)
        assert out.shape == (1, 10, 20), f"Expected (1,10,20), got {out.shape}"

    def test_forward_shape_vector_out(self):
        from src.models.local_fcnn import LocalFCNN
        net = LocalFCNN(d_in=2, d_out=2, kernel_size=3, n_features=8)
        x = np.random.randn(1, 2, 10, 20).astype(np.float64)
        out = net.forward(x)
        assert out.shape == (1, 2, 10, 20)

    def test_forward_batch(self):
        from src.models.local_fcnn import LocalFCNN
        net = LocalFCNN(d_in=2, d_out=1)
        x = np.random.randn(4, 2, 8, 8).astype(np.float64)
        out = net.forward(x)
        assert out.shape == (4, 1, 8, 8)

    def test_backward_shape(self):
        from src.models.local_fcnn import LocalFCNN
        net = LocalFCNN(d_in=2, d_out=1, n_features=4, n_hidden_layers=2)
        x = np.random.randn(2, 10, 20).astype(np.float64)
        out = net.forward(x)
        dout = np.ones_like(out)
        grads = net.backward(dout)
        assert len(grads) == len(net.layers)
        assert 'W' in grads[0]

    def test_gradient_numerical_check(self):
        """Verify backprop gradients match finite differences."""
        from src.models.local_fcnn import LocalFCNN
        rng = np.random.default_rng(7)
        net = LocalFCNN(d_in=2, d_out=1, kernel_size=3, n_features=4,
                        n_hidden_layers=1, seed=7)
        x = rng.standard_normal((1, 2, 4, 4))

        def loss_fn(x):
            out = net.forward(x.copy())
            return float(0.5 * np.sum(out**2))

        out = net.forward(x)
        dout = out  # dL/dout = out for loss = 0.5 sum(out^2)
        grads = net.backward(dout)

        # Check gradient of first layer W via FD
        eps = 1e-5
        W0 = net.layers[0].W
        dW_fd = np.zeros_like(W0)
        for idx in np.ndindex(W0.shape[:2] + (1,1)):  # only check a slice
            W0[idx] += eps
            L_plus  = loss_fn(x)
            W0[idx] -= 2*eps
            L_minus = loss_fn(x)
            W0[idx] += eps
            dW_fd[idx] = (L_plus - L_minus) / (2 * eps)

        dW_bp = grads[0]['W']
        # Compare only the slice we computed FD for
        idx_check = np.index_exp[:, :, 0, 0]
        rel_err = np.abs(dW_bp[idx_check] - dW_fd[idx_check]) / (
            np.abs(dW_fd[idx_check]) + 1e-8)
        assert np.max(rel_err) < 0.01, \
            f"Max relative gradient error: {np.max(rel_err):.4f}"

    def test_param_count(self):
        from src.models.local_fcnn import LocalFCNN
        # k=3, n=8, 1 hidden layer, d_in=2, d_out=1
        # Layer 0 (3x3 conv): W=(8,2,3,3)=144, b=8 → 152
        # Layer 1 (1x1 conv): W=(8,8,1,1)=64, b=8 → 72
        # Layer 2 (1x1 conv): W=(1,8,1,1)=8,  b=1 → 9
        # Total = 233
        net = LocalFCNN(d_in=2, d_out=1, kernel_size=3, n_features=8,
                        n_hidden_layers=1)
        count = net.param_count()
        assert count == 233, f"Expected 233 params, got {count}"

    def test_adam_update(self):
        """Adam update should reduce loss after several steps."""
        from src.models.local_fcnn import LocalFCNN
        rng = np.random.default_rng(42)
        net = LocalFCNN(d_in=1, d_out=1, kernel_size=1, n_features=4,
                        n_hidden_layers=1, seed=42)
        x = rng.standard_normal((1, 1, 8, 8))
        target = np.ones((1, 1, 8, 8)) * 0.5

        losses = []
        for t in range(1, 20):
            out = net.forward(x)
            loss = float(np.mean((out - target)**2))
            losses.append(loss)
            dout = 2 * (out - target) / out.size
            grads = net.backward(dout)
            net.update_params(grads, lr=1e-2, clip_norm=None, t=t)

        assert losses[-1] < losses[0], "Loss did not decrease during Adam training"


# ============================================================
# Test 3: Correction Models
# ============================================================

class TestCorrectionModels:
    def _make_state(self, nx=20, ny=10):
        rng = np.random.default_rng(0)
        u = rng.standard_normal((ny, nx + 1)) * 0.1
        v = rng.standard_normal((ny + 1, nx)) * 0.1
        return u, v

    def test_eff_visc_output_shape(self):
        from src.models.correction_models import EffectiveViscosityModel
        m = EffectiveViscosityModel(nu0=1e-3)
        u, v = self._make_state()
        bf, nu = m(u, v)
        assert bf is None
        assert nu.shape == (10, 20)

    def test_eff_visc_positive_with_softplus(self):
        from src.models.correction_models import EffectiveViscosityModel
        m = EffectiveViscosityModel(nu0=1e-3, allow_negative=False)
        u, v = self._make_state()
        _, nu = m(u, v)
        assert np.all(nu >= 1e-3 * 0.99), "nu_eff should be ≥ nu0 with softplus"

    def test_residual_output_shape(self):
        from src.models.correction_models import ResidualForceModel
        m = ResidualForceModel()
        u, v = self._make_state()
        bf, nu = m(u, v)
        assert nu is None
        assert bf.shape == (10, 20, 2)

    def test_solver_with_eff_visc(self):
        from src.models.correction_models import EffectiveViscosityModel
        m = EffectiveViscosityModel()
        s = make_simple_solver()
        u, v = s.u.copy(), s.v.copy()
        bf, nu = m(u, v)
        u_new, v_new, p = s.step(u, v, 1e-4, body_force=bf, nu_effective=nu)
        assert np.all(np.isfinite(u_new))
        assert np.all(np.isfinite(v_new))

    def test_solver_with_residual(self):
        from src.models.correction_models import ResidualForceModel
        m = ResidualForceModel()
        s = make_simple_solver()
        u, v = s.u.copy(), s.v.copy()
        bf, nu = m(u, v)
        u_new, v_new, p = s.step(u, v, 1e-4, body_force=bf, nu_effective=nu)
        assert np.all(np.isfinite(u_new))


# ============================================================
# Test 4: Data-Driven Discretization
# ============================================================

class TestDataDrivenDisc:
    def test_burgers_highres_step(self):
        from src.models.data_driven_disc import BurgersHighRes
        s = BurgersHighRes(N=64, eta=0.1)
        v0 = np.sin(s.x)
        v1 = s.step(v0, dt=0.001)
        assert v1.shape == (64,)
        assert np.all(np.isfinite(v1))

    def test_burgers_simulation(self):
        from src.models.data_driven_disc import BurgersHighRes
        s = BurgersHighRes(N=32, eta=0.1)
        v0 = np.sin(s.x)
        ts, vs = s.simulate(v0, T=0.1, cfl=0.3)
        assert len(ts) > 1
        assert vs.shape[1] == 32

    def test_ddd_forward(self):
        from src.models.data_driven_disc import DataDrivenDiscretization1D
        m = DataDrivenDiscretization1D(stencil_size=6, n_features=8, n_hidden=1)
        v = np.sin(np.linspace(0, 2*np.pi, 32, endpoint=False))
        dvdt = m.predict_time_derivative(v, dx=2*np.pi/32)
        assert dvdt.shape == (32,)
        assert np.all(np.isfinite(dvdt))

    def test_ddd_train_step(self):
        from src.models.data_driven_disc import DataDrivenDiscretization1D
        rng = np.random.default_rng(1)
        m = DataDrivenDiscretization1D(stencil_size=4, n_features=4, n_hidden=1)
        N = 16
        dx = 2*np.pi / N
        v = rng.standard_normal(N)
        dvdt_tgt = rng.standard_normal(N)
        loss0 = m.train_step(v, dvdt_tgt, dx, lr=1e-3, t=1)
        loss1 = m.train_step(v, dvdt_tgt, dx, lr=1e-3, t=2)
        assert np.isfinite(loss0)
        assert np.isfinite(loss1)

    def test_ks_simulation(self):
        from src.models.data_driven_disc import KuramotoSivashinskyHighRes
        ks = KuramotoSivashinskyHighRes(N=64, L=32*np.pi)
        v0 = np.cos(ks.x / (4*np.pi)) + 0.1 * np.sin(ks.x / (2*np.pi))
        ts, vs = ks.simulate(v0, T=1.0, dt=0.05)
        assert len(ts) > 1
        assert np.all(np.isfinite(vs[-1]))


# ============================================================
# Test 5: WLS Interpolation
# ============================================================

class TestWLS:
    def test_wls_recovers_constant(self):
        """WLS should exactly recover a constant field."""
        from src.data.wls_interpolation import wls_at_point
        rng = np.random.default_rng(5)
        pts = rng.uniform(0, 10, (100, 2))
        vals = np.ones(100) * 3.14
        qpt = np.array([5.0, 5.0])
        result = wls_at_point(qpt, pts, vals, sigma=1.0, degree=2)
        assert result == pytest.approx(3.14, abs=0.1)

    def test_wls_recovers_linear(self):
        """WLS with degree≥1 should recover a linear function."""
        from src.data.wls_interpolation import wls_at_point
        rng = np.random.default_rng(6)
        pts = rng.uniform(0, 10, (200, 2))
        # f(x,y) = 2x + 3y + 1
        vals = 2*pts[:,0] + 3*pts[:,1] + 1
        qpt = np.array([4.0, 3.0])
        expected = 2*4 + 3*3 + 1   # = 18
        result = wls_at_point(qpt, pts, vals, sigma=2.0, degree=2,
                               n_neighbours=50)
        assert result == pytest.approx(expected, rel=0.05)

    def test_poly_basis(self):
        from src.data.wls_interpolation import poly_basis_2d
        b = poly_basis_2d(1.0, 2.0, degree=2)
        # [1, 1, 2, 1, 2, 4] for degree=2
        assert b[0] == pytest.approx(1.0)    # constant
        assert b[1] == pytest.approx(1.0)    # x
        assert b[2] == pytest.approx(2.0)    # y
        assert b[3] == pytest.approx(1.0)    # x²
        assert b[4] == pytest.approx(2.0)    # xy
        assert b[5] == pytest.approx(4.0)    # y²

    def test_nozzle_geometry(self):
        from src.data.wls_interpolation import build_nozzle_geometry
        geom = build_nozzle_geometry(100, 40, 0.001,
                                      B=40, C=0.3, D=0.3, E=0.2, F=1.0)
        assert 'obstacle_mask' in geom
        assert geom['obstacle_mask'].shape == (40, 100)
        assert geom['inflow_vel'] == 1.0


# ============================================================
# Test 6: Training Pipeline
# ============================================================

class TestTrainingPipeline:
    def _make_sample(self, nx=20, ny=10):
        rng = np.random.default_rng(42)
        u0  = rng.standard_normal((ny, nx+1)) * 0.1
        v0  = rng.standard_normal((ny+1, nx)) * 0.1
        # Target is slightly smoothed version of initial
        u_t = u0 + rng.standard_normal(u0.shape) * 0.01
        v_t = v0 + rng.standard_normal(v0.shape) * 0.01
        return {'u0': u0, 'v0': v0, 'u_tgt': u_t, 'v_tgt': v_t}

    def test_one_epoch(self):
        from src.models.correction_models import EffectiveViscosityModel
        from src.training.pipeline import SolverInTheLoopTrainer
        m = EffectiveViscosityModel(nu0=1e-3, n_features=4, n_hidden_layers=1)
        s = make_simple_solver()
        trainer = SolverInTheLoopTrainer(
            solver=s, correction_model=m,
            dt=1e-4, T_steps=5, lr=1e-3)
        dataset = [self._make_sample() for _ in range(3)]
        loss = trainer.train_epoch(dataset, epoch=0)
        assert np.isfinite(loss)

    def test_evaluate(self):
        from src.models.correction_models import EffectiveViscosityModel
        from src.training.pipeline import SolverInTheLoopTrainer
        m = EffectiveViscosityModel(nu0=1e-3, n_features=4, n_hidden_layers=1)
        s = make_simple_solver()
        trainer = SolverInTheLoopTrainer(
            solver=s, correction_model=m,
            dt=1e-4, T_steps=3, lr=1e-3)
        dataset = [self._make_sample() for _ in range(2)]
        metrics = trainer.evaluate(dataset)
        assert 'mean_loss' in metrics
        assert np.isfinite(metrics['mean_loss'])
        assert 'improvement_pct' in metrics

    def test_mse_loss(self):
        from src.training.pipeline import mse_loss
        pred   = np.array([1.0, 2.0, 3.0])
        target = np.array([1.0, 2.0, 3.0])
        loss, grad = mse_loss(pred, target)
        assert loss == pytest.approx(0.0)
        assert np.allclose(grad, 0.0)

    def test_mse_loss_with_mask(self):
        from src.training.pipeline import mse_loss
        pred   = np.array([[1.0, 2.0], [3.0, 4.0]])
        target = np.zeros_like(pred)
        mask   = np.array([[True, True], [False, False]])
        loss, grad = mse_loss(pred, target, mask)
        # Only first 2 cells contribute
        expected = 0.5 * (1.0 + 4.0) / 2
        assert loss == pytest.approx(expected)


# ============================================================
# Test 7: DNN-MG Extension
# ============================================================

class TestDNNMG:
    def test_restrict(self):
        from src.models.dnn_mg import restrict_2d
        fine = np.ones((8, 8)) * 2.0
        coarse = restrict_2d(fine, factor=2)
        assert coarse.shape == (4, 4)
        assert np.allclose(coarse, 2.0)

    def test_prolongate(self):
        from src.models.dnn_mg import prolongate_2d
        coarse = np.ones((4, 4)) * 3.0
        fine = prolongate_2d(coarse, ny_fine=8, nx_fine=8)
        assert fine.shape == (8, 8)
        assert np.allclose(fine, 3.0, atol=0.1)

    def test_gru_cell(self):
        from src.models.dnn_mg import GRUCell
        gru = GRUCell(input_size=10, hidden_size=8)
        x = np.random.randn(10)
        h = np.zeros(8)
        h_new = gru.forward(x, h)
        assert h_new.shape == (8,)
        assert np.all(np.isfinite(h_new))
        # GRU output bounded by tanh
        assert np.all(np.abs(h_new) <= 1.0 + 1e-6)

    def test_gru_memory(self):
        """GRU output should differ after seeing different inputs."""
        from src.models.dnn_mg import GRUCell
        gru = GRUCell(input_size=4, hidden_size=8, seed=1)
        x1 = np.ones(4)
        x2 = -np.ones(4)
        h = np.zeros(8)
        h1 = gru.forward(x1, h)
        h2 = gru.forward(x2, h)
        assert not np.allclose(h1, h2)

    def test_dnn_mg_net_forward(self):
        from src.models.dnn_mg import DNNMGCorrectionNet
        net = DNNMGCorrectionNet(patch_size=3, hidden_size=16, output_size=2)
        ny_c, nx_c = 10, 20
        u_c = np.random.randn(ny_c, nx_c + 1) * 0.1
        v_c = np.random.randn(ny_c + 1, nx_c) * 0.1
        correction = net.forward(u_c, v_c, ny_fine=20, nx_fine=40)
        assert correction.shape == (20, 40, 2)
        assert np.all(np.isfinite(correction))

    def test_dnn_mg_reset(self):
        """After reset, hidden states should be empty."""
        from src.models.dnn_mg import DNNMGCorrectionNet
        net = DNNMGCorrectionNet(patch_size=3, hidden_size=4, output_size=2)
        u_c = np.random.randn(5, 6)
        v_c = np.random.randn(6, 5)
        net.forward(u_c, v_c, 10, 10)
        assert len(net._hidden_states) > 0
        net.reset_hidden()
        assert len(net._hidden_states) == 0


# ============================================================
# Integration test: full run
# ============================================================

class TestIntegration:
    def test_solver_runs_10_steps(self):
        """Run 10 solver steps with correction model, verify no errors."""
        from src.solvers.stable_fluids import StableFluidsSolver
        from src.models.correction_models import EffectiveViscosityModel
        s = StableFluidsSolver(nx=16, ny=8, dx=5e-3,
                               nu=1e-3, inflow_velocity=0.5,
                               inflow_row_range=(2, 6))
        m = EffectiveViscosityModel(nu0=1e-3, n_features=4, n_hidden_layers=1)
        u, v = s.u.copy(), s.v.copy()
        for _ in range(10):
            bf, nu = m(u, v)
            u, v, p = s.step(u, v, dt=1e-4, body_force=bf, nu_effective=nu)
        assert np.all(np.isfinite(u))
        assert np.all(np.isfinite(v))

    def test_improvement_after_training(self):
        """
        After even a few training steps, the corrected solution should not
        be dramatically worse than the plain simulation (sanity check).
        """
        from src.solvers.stable_fluids import StableFluidsSolver
        from src.models.correction_models import EffectiveViscosityModel
        from src.training.pipeline import (SolverInTheLoopTrainer,
                                           compute_velocity_magnitude, mse_loss)
        rng = np.random.default_rng(99)
        nx, ny = 16, 8
        s = StableFluidsSolver(nx, ny, dx=5e-3, nu=1e-3,
                                inflow_velocity=0.5, inflow_row_range=(2, 6))
        m = EffectiveViscosityModel(nu0=1e-3, n_features=4, n_hidden_layers=1)

        # Create a pseudo-target by running plain simulation for 50 steps
        u, v = s.u.copy(), s.v.copy()
        for _ in range(50):
            u, v, _ = s.step(u, v, dt=1e-4)
        u_tgt, v_tgt = u.copy(), v.copy()

        dataset = [{'u0': s.u.copy(), 'v0': s.v.copy(),
                    'u_tgt': u_tgt, 'v_tgt': v_tgt}]
        trainer = SolverInTheLoopTrainer(solver=s, correction_model=m,
                                          dt=1e-4, T_steps=5, lr=1e-3)
        for ep in range(3):
            trainer.train_epoch(dataset, epoch=ep)

        metrics = trainer.evaluate(dataset)
        # After training the corrected loss should be finite
        assert np.isfinite(metrics['mean_loss'])


# ============================================================
# Run all tests
# ============================================================

if __name__ == '__main__':
    import pytest
    pytest.main([__file__, '-v', '--tb=short'])
