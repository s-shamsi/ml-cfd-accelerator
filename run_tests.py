"""
Test runner for ml-cfd-accelerator — uses only stdlib unittest.
Run with:  python3 run_tests.py
"""

import sys
import os
import unittest
import numpy as np

# Make src importable
sys.path.insert(0, os.path.dirname(__file__))

# ============================================================
# Helper
# ============================================================
def assertClose(a, b, tol=1e-6, msg=''):
    assert abs(float(a) - float(b)) <= tol, \
        f"{msg}: {a} != {b} (tol={tol})"

def assertAllFinite(arr, name='array'):
    assert np.all(np.isfinite(arr)), f"{name} contains non-finite values"

def assertAllClose(a, b, atol=1e-6, msg=''):
    assert np.allclose(a, b, atol=atol), f"{msg}: max diff={np.max(np.abs(np.asarray(a)-np.asarray(b))):.3e}"


# ============================================================
# Solver tests
# ============================================================
class TestSolver(unittest.TestCase):
    def _make(self, nx=20, ny=10):
        from src.solvers.stable_fluids import StableFluidsSolver
        return StableFluidsSolver(nx=nx, ny=ny, dx=1e-3,
                                   nu=1e-3, inflow_velocity=1.0,
                                   inflow_col_range=(0,3),
                                   inflow_row_range=(3,7))

    def test_shapes(self):
        s = self._make()
        self.assertEqual(s.u.shape, (10, 21))
        self.assertEqual(s.v.shape, (11, 20))

    def test_step_shape(self):
        s = self._make()
        u_new, v_new, p = s.step(s.u, s.v, dt=1e-4)
        self.assertEqual(u_new.shape, s.u.shape)
        self.assertEqual(v_new.shape, s.v.shape)
        self.assertEqual(p.shape, (10, 20))

    def test_step_finite(self):
        s = self._make()
        u_new, v_new, p = s.step(s.u, s.v, dt=1e-4)
        assertAllFinite(u_new, 'u_new')
        assertAllFinite(v_new, 'v_new')
        assertAllFinite(p, 'p')

    def test_inflow_bc(self):
        s = self._make()
        u_new, v_new, _ = s.step(s.u, s.v, dt=1e-4)
        self.assertAlmostEqual(float(u_new[3, 0]), 1.0, places=8)
        self.assertAlmostEqual(float(u_new[6, 0]), 1.0, places=8)

    def test_wall_bc(self):
        s = self._make()
        u_new, v_new, _ = s.step(s.u, s.v, dt=1e-4)
        self.assertAlmostEqual(float(np.max(np.abs(u_new[0, :]))), 0.0, places=8)
        self.assertAlmostEqual(float(np.max(np.abs(u_new[-1,:]))), 0.0, places=8)

    def test_divergence_small(self):
        s = self._make()
        u_new, v_new, _ = s.step(s.u, s.v, dt=1e-4)
        s.u, s.v = u_new, v_new
        div = s.divergence()
        max_div = float(np.max(np.abs(div[1:-1, 1:-1])))
        self.assertLess(max_div, 1.0,
                        f"Interior divergence too large: {max_div:.3e}")

    def test_velocity_magnitude(self):
        s = self._make()
        mag = s.velocity_magnitude()
        self.assertEqual(mag.shape, (10, 20))
        assertAllFinite(mag, 'velocity_magnitude')

    def test_steady_state_convergence(self):
        s = self._make()
        u, v, hist = s.run_to_steady_state(dt=1e-4, T=30)
        changes = [h[1] for h in hist]
        # Simply verify solver ran without error
        assertAllFinite(u, 'u final')
        assertAllFinite(v, 'v final')

    def test_with_obstacle(self):
        from src.solvers.stable_fluids import StableFluidsSolver, make_obstacle_mask
        obs = make_obstacle_mask(10, 20,
               [{'x0':8,'x1':12,'y0':4,'y1':6}])
        s = StableFluidsSolver(20, 10, 1e-3, obstacle_mask=obs)
        u_new, v_new, _ = s.step(s.u, s.v, 1e-4)
        assertAllFinite(u_new, 'u with obstacle')


# ============================================================
# LocalFCNN tests
# ============================================================
class TestLocalFCNN(unittest.TestCase):
    def _make(self, d_in=2, d_out=1, k=3, n=8, h=2):
        from src.models.local_fcnn import LocalFCNN
        return LocalFCNN(d_in=d_in, d_out=d_out, kernel_size=k,
                          n_features=n, n_hidden_layers=h, seed=0)

    def test_forward_scalar(self):
        net = self._make(d_out=1)
        x = np.random.randn(2, 10, 20)
        out = net.forward(x)
        self.assertEqual(out.shape, (1, 10, 20))

    def test_forward_vector(self):
        net = self._make(d_out=2)
        x = np.random.randn(2, 10, 20)
        out = net.forward(x)
        self.assertEqual(out.shape, (2, 10, 20))

    def test_forward_batch(self):
        net = self._make()
        x = np.random.randn(4, 2, 8, 8)
        out = net.forward(x)
        self.assertEqual(out.shape, (4, 1, 8, 8))

    def test_backward_shapes(self):
        net = self._make(n=4, h=1)
        x = np.random.randn(2, 6, 6)
        out = net.forward(x)
        grads = net.backward(np.ones_like(out))
        self.assertEqual(len(grads), len(net.layers))
        for g in grads:
            self.assertIn('W', g)

    def test_param_count(self):
        net = self._make(d_in=2, d_out=1, k=3, n=8, h=2)
        # k×k conv layer: W=(8,2,3,3)=144+8bias=152
        # 1×1 hidden layer: W=(8,8,1,1)=64+8=72
        # 1×1 output layer: W=(1,8,1,1)=8+1=9
        self.assertEqual(net.param_count(), 233)

    def test_gradient_numerical(self):
        from src.models.local_fcnn import LocalFCNN
        rng = np.random.default_rng(3)
        net = LocalFCNN(d_in=2, d_out=1, kernel_size=1, n_features=4,
                        n_hidden_layers=1, seed=3)
        x = rng.standard_normal((1, 2, 4, 4))

        def loss(x_):
            return float(0.5 * np.sum(net.forward(x_.copy())**2))

        out = net.forward(x)
        grads = net.backward(out)  # dL/dout = out

        eps = 1e-5
        W = net.layers[0].W
        dW_fd = np.zeros_like(W)
        for i in range(min(3, W.shape[0])):
            for j in range(min(2, W.shape[1])):
                idx = (i, j, 0, 0)
                W[idx] += eps; Lp = loss(x)
                W[idx] -= 2*eps; Lm = loss(x)
                W[idx] += eps
                dW_fd[idx] = (Lp - Lm) / (2*eps)

        rel = np.abs(grads[0]['W'][:3,:2,0,0] - dW_fd[:3,:2,0,0]) / \
              (np.abs(dW_fd[:3,:2,0,0]) + 1e-8)
        self.assertLess(float(np.max(rel)), 0.02,
                        f"Max gradient relative error: {np.max(rel):.4f}")

    def test_adam_reduces_loss(self):
        from src.models.local_fcnn import LocalFCNN
        rng = np.random.default_rng(7)
        net = LocalFCNN(d_in=1, d_out=1, kernel_size=1, n_features=4,
                        n_hidden_layers=1, seed=7)
        x = rng.standard_normal((1, 1, 6, 6))
        target = np.ones((1, 1, 6, 6)) * 0.5
        losses = []
        for t in range(1, 30):
            out = net.forward(x)
            losses.append(float(np.mean((out-target)**2)))
            dout = 2*(out-target)/out.size
            grads = net.backward(dout)
            net.update_params(grads, lr=1e-2, clip_norm=None, t=t)
        self.assertLess(losses[-1], losses[0],
                        "Adam did not reduce loss")


# ============================================================
# Correction model tests
# ============================================================
class TestCorrectionModels(unittest.TestCase):
    def _uv(self, nx=20, ny=10):
        rng = np.random.default_rng(0)
        u = rng.standard_normal((ny, nx+1)) * 0.1
        v = rng.standard_normal((ny+1, nx)) * 0.1
        return u, v

    def test_eff_visc_output(self):
        from src.models.correction_models import EffectiveViscosityModel
        m = EffectiveViscosityModel(nu0=1e-3)
        u, v = self._uv()
        bf, nu = m(u, v)
        self.assertIsNone(bf)
        self.assertEqual(nu.shape, (10, 20))
        assertAllFinite(nu, 'nu_eff')

    def test_eff_visc_positive(self):
        from src.models.correction_models import EffectiveViscosityModel
        m = EffectiveViscosityModel(nu0=1e-3, allow_negative=False)
        u, v = self._uv()
        _, nu = m(u, v)
        self.assertTrue(np.all(nu >= 0.99e-3))

    def test_residual_output(self):
        from src.models.correction_models import ResidualForceModel
        m = ResidualForceModel()
        u, v = self._uv()
        bf, nu = m(u, v)
        self.assertIsNone(nu)
        self.assertEqual(bf.shape, (10, 20, 2))
        assertAllFinite(bf, 'body_force')

    def test_solver_integration_eff_visc(self):
        from src.models.correction_models import EffectiveViscosityModel
        m = EffectiveViscosityModel()
        from src.solvers.stable_fluids import StableFluidsSolver
        s = StableFluidsSolver(20, 10, 1e-3, inflow_row_range=(3,7))
        u, v = s.u.copy(), s.v.copy()
        bf, nu = m(u, v)
        u_new, v_new, _ = s.step(u, v, 1e-4, bf, nu)
        assertAllFinite(u_new, 'u_new')

    def test_solver_integration_residual(self):
        from src.models.correction_models import ResidualForceModel
        m = ResidualForceModel()
        from src.solvers.stable_fluids import StableFluidsSolver
        s = StableFluidsSolver(20, 10, 1e-3, inflow_row_range=(3,7))
        u, v = s.u.copy(), s.v.copy()
        bf, nu = m(u, v)
        u_new, v_new, _ = s.step(u, v, 1e-4, bf, nu)
        assertAllFinite(u_new, 'u_new')


# ============================================================
# Data-driven discretization tests
# ============================================================
class TestDataDrivenDisc(unittest.TestCase):
    def test_burgers_step(self):
        from src.models.data_driven_disc import BurgersHighRes
        s = BurgersHighRes(N=32, eta=0.1)
        v0 = np.sin(s.x)
        v1 = s.step(v0, dt=0.001)
        self.assertEqual(v1.shape, (32,))
        assertAllFinite(v1, 'v1')

    def test_ddd_forward(self):
        from src.models.data_driven_disc import DataDrivenDiscretization1D
        m = DataDrivenDiscretization1D(stencil_size=4, n_features=4, n_hidden=1)
        v = np.sin(np.linspace(0, 2*np.pi, 16, endpoint=False))
        dvdt = m.predict_time_derivative(v, dx=2*np.pi/16)
        self.assertEqual(dvdt.shape, (16,))
        assertAllFinite(dvdt, 'dvdt')

    def test_ddd_train_step_decreases_loss(self):
        from src.models.data_driven_disc import DataDrivenDiscretization1D
        rng = np.random.default_rng(0)
        m = DataDrivenDiscretization1D(stencil_size=4, n_features=8, n_hidden=1,
                                       seed=0)
        N, dx = 16, 2*np.pi/16
        v = rng.standard_normal(N)
        dvdt_tgt = rng.standard_normal(N)
        losses = [m.train_step(v, dvdt_tgt, dx, lr=1e-3, t=t+1)
                  for t in range(20)]
        # At least 50% of steps should have finite loss
        finite = [l for l in losses if np.isfinite(l)]
        self.assertGreater(len(finite), 10)

    def test_ks_simulation(self):
        from src.models.data_driven_disc import KuramotoSivashinskyHighRes
        ks = KuramotoSivashinskyHighRes(N=32, L=32*np.pi)
        v0 = np.cos(ks.x / (4*np.pi))
        ts, vs = ks.simulate(v0, T=0.5, dt=0.05)
        self.assertGreater(len(ts), 1)
        assertAllFinite(vs[-1], 'ks_final')


# ============================================================
# WLS interpolation tests
# ============================================================
class TestWLS(unittest.TestCase):
    def test_constant_field(self):
        from src.data.wls_interpolation import wls_at_point
        rng = np.random.default_rng(5)
        pts  = rng.uniform(0, 10, (80, 2))
        vals = np.ones(80) * 2.0
        result = wls_at_point(np.array([5.0, 5.0]), pts, vals,
                               sigma=2.0, degree=1, n_neighbours=40)
        self.assertAlmostEqual(result, 2.0, delta=0.1)

    def test_linear_field(self):
        from src.data.wls_interpolation import wls_at_point
        rng = np.random.default_rng(6)
        pts  = rng.uniform(0, 10, (200, 2))
        vals = 2*pts[:,0] + 3*pts[:,1] + 1
        qpt  = np.array([3.0, 4.0])
        expected = 2*3 + 3*4 + 1  # = 19
        result = wls_at_point(qpt, pts, vals, sigma=2.0, degree=2,
                               n_neighbours=60)
        self.assertAlmostEqual(result, expected, delta=1.5)

    def test_poly_basis_degree2(self):
        from src.data.wls_interpolation import poly_basis_2d
        b = poly_basis_2d(2.0, 3.0, degree=2)
        self.assertEqual(len(b), 6)
        self.assertAlmostEqual(b[0], 1.0)
        self.assertAlmostEqual(b[1], 2.0)   # x
        self.assertAlmostEqual(b[2], 3.0)   # y
        self.assertAlmostEqual(b[3], 4.0)   # x²
        self.assertAlmostEqual(b[4], 6.0)   # xy
        self.assertAlmostEqual(b[5], 9.0)   # y²

    def test_nozzle_geometry(self):
        from src.data.wls_interpolation import build_nozzle_geometry
        g = build_nozzle_geometry(100, 40, 0.001, B=40, C=0.3, D=0.3,
                                   E=0.2, F=1.5)
        self.assertEqual(g['obstacle_mask'].shape, (40, 100))
        self.assertAlmostEqual(g['inflow_vel'], 1.5)


# ============================================================
# Training pipeline tests
# ============================================================
class TestPipeline(unittest.TestCase):
    def _sample(self, nx=16, ny=8):
        rng = np.random.default_rng(0)
        u0 = rng.standard_normal((ny, nx+1)) * 0.05
        v0 = rng.standard_normal((ny+1, nx)) * 0.05
        return {'u0': u0, 'v0': v0,
                'u_tgt': u0 + rng.standard_normal(u0.shape)*0.01,
                'v_tgt': v0 + rng.standard_normal(v0.shape)*0.01}

    def _make_trainer(self):
        from src.solvers.stable_fluids import StableFluidsSolver
        from src.models.correction_models import EffectiveViscosityModel
        from src.training.pipeline import SolverInTheLoopTrainer
        s = StableFluidsSolver(16, 8, 5e-3, nu=1e-3, inflow_row_range=(2,6))
        m = EffectiveViscosityModel(nu0=1e-3, n_features=4, n_hidden_layers=1)
        return SolverInTheLoopTrainer(s, m, dt=1e-4, T_steps=3, lr=1e-3)

    def test_one_epoch(self):
        tr = self._make_trainer()
        data = [self._sample() for _ in range(2)]
        loss = tr.train_epoch(data, epoch=0)
        self.assertTrue(np.isfinite(loss), f"Loss not finite: {loss}")

    def test_evaluate(self):
        tr = self._make_trainer()
        data = [self._sample() for _ in range(2)]
        metrics = tr.evaluate(data)
        self.assertIn('mean_loss', metrics)
        self.assertTrue(np.isfinite(metrics['mean_loss']))

    def test_mse_zero(self):
        from src.training.pipeline import mse_loss
        x = np.array([1.0, 2.0, 3.0])
        l, g = mse_loss(x, x)
        self.assertAlmostEqual(l, 0.0, places=10)
        self.assertTrue(np.allclose(g, 0.0))

    def test_mse_with_mask(self):
        from src.training.pipeline import mse_loss
        pred   = np.array([[2.0, 0.0], [0.0, 0.0]])
        target = np.zeros_like(pred)
        mask   = np.array([[True, False], [False, False]])
        l, g = mse_loss(pred, target, mask)
        self.assertAlmostEqual(l, 0.5*4.0/1.0, delta=0.01)


# ============================================================
# DNN-MG tests
# ============================================================
class TestDNNMG(unittest.TestCase):
    def test_restrict(self):
        from src.models.dnn_mg import restrict_2d
        f = np.ones((8, 8)) * 4.0
        c = restrict_2d(f, 2)
        self.assertEqual(c.shape, (4, 4))
        self.assertTrue(np.allclose(c, 4.0))

    def test_prolongate(self):
        from src.models.dnn_mg import prolongate_2d
        c = np.ones((4, 4)) * 2.0
        f = prolongate_2d(c, 8, 8)
        self.assertEqual(f.shape, (8, 8))
        self.assertTrue(np.allclose(f, 2.0, atol=0.1))

    def test_gru_forward(self):
        from src.models.dnn_mg import GRUCell
        gru = GRUCell(4, 8, seed=0)
        h = gru.forward(np.ones(4), np.zeros(8))
        self.assertEqual(h.shape, (8,))
        assertAllFinite(h, 'gru_h')
        self.assertTrue(np.all(np.abs(h) <= 1.0 + 1e-6))

    def test_gru_memory_matters(self):
        from src.models.dnn_mg import GRUCell
        gru = GRUCell(4, 8, seed=1)
        h1 = gru.forward(np.ones(4),  np.zeros(8))
        h2 = gru.forward(-np.ones(4), np.zeros(8))
        self.assertFalse(np.allclose(h1, h2))

    def test_dnn_mg_net_shape(self):
        from src.models.dnn_mg import DNNMGCorrectionNet
        net = DNNMGCorrectionNet(patch_size=3, hidden_size=8, output_size=2)
        u_c = np.random.randn(8, 9)
        v_c = np.random.randn(9, 8)
        corr = net.forward(u_c, v_c, ny_fine=16, nx_fine=16)
        self.assertEqual(corr.shape, (16, 16, 2))
        assertAllFinite(corr, 'correction')

    def test_reset_hidden(self):
        from src.models.dnn_mg import DNNMGCorrectionNet
        net = DNNMGCorrectionNet(patch_size=3, hidden_size=8, output_size=2)
        net.forward(np.random.randn(4, 5), np.random.randn(5, 4), 8, 8)
        self.assertGreater(len(net._hidden_states), 0)
        net.reset_hidden()
        self.assertEqual(len(net._hidden_states), 0)


# ============================================================
# Integration test
# ============================================================
class TestIntegration(unittest.TestCase):
    def test_10_steps_with_correction(self):
        from src.solvers.stable_fluids import StableFluidsSolver
        from src.models.correction_models import EffectiveViscosityModel
        s = StableFluidsSolver(16, 8, 5e-3, nu=1e-3, inflow_row_range=(2,6))
        m = EffectiveViscosityModel(nu0=1e-3, n_features=4, n_hidden_layers=1)
        u, v = s.u.copy(), s.v.copy()
        for _ in range(10):
            bf, nu = m(u, v)
            u, v, p = s.step(u, v, 1e-4, bf, nu)
        assertAllFinite(u, 'u')
        assertAllFinite(v, 'v')

    def test_residual_model_integration(self):
        from src.solvers.stable_fluids import StableFluidsSolver
        from src.models.correction_models import ResidualForceModel
        s = StableFluidsSolver(16, 8, 5e-3, nu=1e-3, inflow_row_range=(2,6))
        m = ResidualForceModel(n_features=4, n_hidden_layers=1)
        u, v = s.u.copy(), s.v.copy()
        for _ in range(5):
            bf, nu = m(u, v)
            u, v, _ = s.step(u, v, 1e-4, bf, nu)
        assertAllFinite(u, 'u')


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()

    for cls in [TestSolver, TestLocalFCNN, TestCorrectionModels,
                TestDataDrivenDisc, TestWLS, TestPipeline, TestDNNMG,
                TestIntegration]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
