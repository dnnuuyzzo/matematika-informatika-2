"""
Unit Test Resmi untuk Pustaka Matematika Gradient Descent (unittest).

Pengujian mencakup:
1. Operasi vektor, matriks, standardisasi fitur, dan validasi input ValueError.
2. Fungsi aktivasi (Sigmoid, ReLU, Tanh) beserta verifikasi turunan terhadap beda hingga.
3. Kesesuaian gradien analitik vs gradien numerik beda hingga pusat (Logistik & Linear, dengan/tanpa L2).
4. Perilaku seluruh optimizer (Batch GD, SGD, Momentum, Adam).
5. Konvergensi optimisasi fungsi matematis umum 1D (termasuk deteksi divergensi alpha > 2/L)
   dan 2D (lembah elips dengan GD, Momentum, Adam, serta mode gradien numerik).
6. Metrik evaluasi klasifikasi biner (Confusion Matrix, Accuracy, Precision, Recall, F1, ROC AUC).
"""

import importlib
import math
import sys
import unittest
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

gd = importlib.import_module("LIBRARY - (Gradient Descent) Math Library")


class TestGradientDescentMathLibrary(unittest.TestCase):
    """Kumpulan pengujian otomatis untuk seluruh fungsi pustaka Gradient Descent."""

    def test_vector_matrix_and_standardization(self) -> None:
        """Menguji operasi vektor, matriks, dan standardisasi Z-score."""
        self.assertAlmostEqual(gd.dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), 32.0, places=9)
        self.assertEqual(gd.add([1.0, 2.0], [3.0, 4.0]), [4.0, 6.0])
        self.assertEqual(gd.subtract([5.0, 2.0], [3.0, 4.0]), [2.0, -2.0])
        self.assertEqual(gd.multiply_scalar(2.5, [2.0, -4.0]), [5.0, -10.0])
        self.assertEqual(gd.multiply_elementwise([2.0, 3.0], [4.0, -1.0]), [8.0, -3.0])
        self.assertAlmostEqual(gd.magnitude([3.0, 4.0]), 5.0, places=9)
        self.assertEqual(gd.normalize([3.0, 4.0]), [0.6, 0.8])
        self.assertEqual(gd.transpose([[1, 2], [3, 4]]), [[1.0, 3.0], [2.0, 4.0]])
        self.assertEqual(gd.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]), [[19.0, 22.0], [43.0, 50.0]])
        self.assertEqual(gd.matvec([[1, 2], [3, 4]], [2, 1]), [4.0, 10.0])

        X = [[10.0, 100.0], [20.0, 200.0], [30.0, 300.0]]
        Z = gd.standardize(X)
        means = gd.row_means(Z)
        for m_val in means:
            self.assertAlmostEqual(m_val, 0.0, places=9)
        for col in gd.transpose(Z):
            std_col = math.sqrt(sum(v * v for v in col) / len(col))
            self.assertAlmostEqual(std_col, 1.0, places=9)

    def test_input_validation_errors(self) -> None:
        """Menguji bahwa input tidak valid membangkitkan ValueError secara konsisten."""
        with self.assertRaises(ValueError):
            gd.dot([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            gd.matmul([[1.0, 2.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            gd.binary_cross_entropy([], [])
        with self.assertRaises(ValueError):
            gd.gradient_descent_step([1.0], 0.0, [0.5], 0.1, learning_rate=-0.1)
        with self.assertRaises(ValueError):
            gd.adam_step([1.0], 0.0, [0.5], 0.1, [0.0], 0.0, [0.0], 0.0, t=0)
        with self.assertRaises(ValueError):
            gd.minimize_nd(lambda v: v[0] ** 2, [1.0], optimizer="tidak_ada")

    def test_activations_and_numerical_derivatives(self) -> None:
        """Menguji fungsi aktivasi dan kesesuaian turunannya dengan beda hingga pusat."""
        self.assertAlmostEqual(gd.sigmoid(0.0), 0.5, places=9)
        self.assertAlmostEqual(gd.sigmoid(1000.0), 1.0, places=9)
        self.assertAlmostEqual(gd.sigmoid(-1000.0), 0.0, places=9)
        self.assertEqual(gd.relu(-3.5), 0.0)
        self.assertEqual(gd.relu(2.5), 2.5)
        self.assertEqual(gd.relu_derivative(-1.0), 0.0)
        self.assertEqual(gd.relu_derivative(1.0), 1.0)

        for z in [-2.0, -0.5, 0.0, 0.75, 2.0]:
            num_sig = gd.numerical_gradient_1d(gd.sigmoid, z, h=1e-6)
            self.assertAlmostEqual(gd.sigmoid_derivative(z), num_sig, places=6)
            num_tanh = gd.numerical_gradient_1d(gd.tanh, z, h=1e-6)
            self.assertAlmostEqual(gd.tanh_derivative(z), num_tanh, places=6)

    def test_analytic_vs_numeric_gradient_logistic(self) -> None:
        """Memverifikasi gradien analitik Binary Cross-Entropy (+L2) terhadap beda hingga pusat."""
        X = [[1.2, -0.7, 0.3], [-0.5, 1.4, -1.1], [0.8, 0.2, 1.5], [-1.3, -0.9, 0.4]]
        y = [1, 0, 1, 0]
        W = [0.4, -0.6, 0.25]
        b = -0.15

        for lam in (0.0, 1.5):
            def obj(theta: list) -> float:
                w_curr, b_curr = theta[:-1], theta[-1]
                y_hat = [gd.sigmoid(gd.dot(row, w_curr) + b_curr) for row in X]
                return gd.binary_cross_entropy(y, y_hat, lambda_l2=lam, weights=w_curr)

            y_pred = [gd.sigmoid(gd.dot(row, W) + b) for row in X]
            dW, db = gd.compute_gradient_logistic(X, y, y_pred, lambda_l2=lam, W=W)
            num_grad = gd.numerical_gradient(obj, W + [b], h=1e-6)

            for analytic, numeric in zip(dW + [db], num_grad):
                self.assertAlmostEqual(analytic, numeric, places=6)

    def test_analytic_vs_numeric_gradient_linear(self) -> None:
        """Memverifikasi gradien analitik Half-MSE (+L2) terhadap beda hingga pusat."""
        X = [[1.0, 2.0], [2.0, -1.0], [-1.5, 0.5], [0.5, 3.0]]
        y = [3.5, 0.2, -2.0, 4.1]
        W = [0.7, -0.3]
        b = 0.5

        for lam in (0.0, 2.0):
            def obj(theta: list) -> float:
                w_curr, b_curr = theta[:-1], theta[-1]
                y_hat = [gd.dot(row, w_curr) + b_curr for row in X]
                return gd.half_mean_squared_error(y, y_hat, lambda_l2=lam, weights=w_curr)

            y_pred = [gd.dot(row, W) + b for row in X]
            dW, db = gd.compute_gradient_linear(X, y, y_pred, lambda_l2=lam, W=W)
            num_grad = gd.numerical_gradient(obj, W + [b], h=1e-6)

            for analytic, numeric in zip(dW + [db], num_grad):
                self.assertAlmostEqual(analytic, numeric, places=6)

    def test_all_optimizers_on_logistic_problem(self) -> None:
        """Menguji bahwa Batch GD, SGD, Momentum, dan Adam menurunkan fungsi biaya logistik."""
        X = [[1.5, -1.0], [2.0, -1.5], [-1.5, 1.0], [-2.0, 1.8]]
        y = [1, 1, 0, 0]

        for mode in ("gd", "sgd", "momentum", "adam"):
            W, b = [0.0, 0.0], 0.0
            vW, vb = [0.0, 0.0], 0.0
            mW, mb = [0.0, 0.0], 0.0
            initial_loss = gd.binary_cross_entropy(y, [gd.sigmoid(gd.dot(row, W) + b) for row in X])

            for t in range(1, 201):
                if mode == "sgd":
                    idx = (t - 1) % len(X)
                    yp_i = [gd.sigmoid(gd.dot(X[idx], W) + b)]
                    dW, db = gd.compute_gradient_logistic([X[idx]], [y[idx]], yp_i)
                    W, b = gd.sgd_step(W, b, dW, db, learning_rate=0.2)
                else:
                    y_pred = [gd.sigmoid(gd.dot(row, W) + b) for row in X]
                    dW, db = gd.compute_gradient_logistic(X, y, y_pred)
                    if mode == "gd":
                        W, b = gd.gradient_descent_step(W, b, dW, db, learning_rate=0.2)
                    elif mode == "momentum":
                        W, b, vW, vb = gd.momentum_step(W, b, dW, db, vW, vb, learning_rate=0.2, beta=0.9)
                    else:
                        W, b, mW, mb, vW, vb = gd.adam_step(
                            W, b, dW, db, mW, mb, vW, vb, t=t, learning_rate=0.1
                        )

            final_loss = gd.binary_cross_entropy(y, [gd.sigmoid(gd.dot(row, W) + b) for row in X])
            self.assertLess(final_loss, initial_loss)
            self.assertLess(final_loss, 0.05, msg=f"Optimizer {mode} belum konvergen dengan baik.")

    def test_minimize_1d_convergence_and_divergence(self) -> None:
        """Menguji konvergensi minimize_1d dan perilaku divergen saat alpha > 2/L."""
        f = lambda x: (x - 3.0) ** 2 + 2.0
        df = lambda x: 2.0 * (x - 3.0)

        # Konvergen stabil (alpha = 0.2 < 2/L = 1.0)
        res_ok = gd.minimize_1d(f, x0=-1.0, grad_f=df, learning_rate=0.2, n_iterations=100)
        self.assertAlmostEqual(res_ok["x_opt"], 3.0, places=5)
        self.assertAlmostEqual(res_ok["f_opt"], 2.0, places=5)

        # Mode gradien numerik otomatis (grad_f=None)
        res_num = gd.minimize_1d(f, x0=-1.0, grad_f=None, learning_rate=0.2, n_iterations=100)
        self.assertAlmostEqual(res_num["x_opt"], 3.0, places=5)

        # Divergen saat alpha = 1.05 > 2/L = 1.0
        res_div = gd.minimize_1d(f, x0=-1.0, grad_f=df, learning_rate=1.05, n_iterations=40)
        self.assertGreater(abs(res_div["x_opt"] - 3.0), abs(-1.0 - 3.0))

    def test_minimize_nd_2d_elliptical_bowl(self) -> None:
        """Menguji konvergensi minimize_nd pada lembah elips f(x, y) = x^2 + 10y^2."""
        f = lambda v: v[0] ** 2 + 10.0 * (v[1] ** 2)
        grad_f = lambda v: [2.0 * v[0], 20.0 * v[1]]

        for opt, lr, iters in [("gd", 0.08, 120), ("momentum", 0.08, 120), ("adam", 0.25, 250)]:
            res = gd.minimize_nd(f, [4.0, 2.0], grad_f=grad_f, learning_rate=lr, n_iterations=iters, optimizer=opt)
            self.assertLess(res["f_opt"], 1e-3, msg=f"minimize_nd gagal konvergen pada optimizer={opt}")
            self.assertAlmostEqual(res["x_opt"][0], 0.0, places=2)
            self.assertAlmostEqual(res["x_opt"][1], 0.0, places=2)

        # Mode gradien numerik otomatis (grad_f=None)
        res_num = gd.minimize_nd(f, [4.0, 2.0], grad_f=None, learning_rate=0.08, n_iterations=120, optimizer="gd")
        self.assertLess(res_num["f_opt"], 1e-3)

    def test_classification_metrics(self) -> None:
        """Menguji metrik klasifikasi termasuk ROC AUC dengan nilai probabilitas kembar."""
        y_true = [1, 0, 1, 1, 0, 0]
        y_hat = [1, 0, 1, 0, 0, 1]
        self.assertEqual(gd.confusion_matrix(y_true, y_hat), (2, 2, 1, 1))
        self.assertAlmostEqual(gd.accuracy(y_true, y_hat), 4.0 / 6.0, places=9)
        self.assertAlmostEqual(gd.precision(y_true, y_hat), 2.0 / 3.0, places=9)
        self.assertAlmostEqual(gd.recall(y_true, y_hat), 2.0 / 3.0, places=9)
        self.assertAlmostEqual(gd.f1_score(y_true, y_hat), 2.0 / 3.0, places=9)

        # ROC AUC sempurna & kasus tie
        self.assertAlmostEqual(gd.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=9)
        self.assertAlmostEqual(gd.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=9)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGradientDescentMathLibrary)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print("[PASS] Seluruh unit test Gradient Descent Math Library berhasil.")
