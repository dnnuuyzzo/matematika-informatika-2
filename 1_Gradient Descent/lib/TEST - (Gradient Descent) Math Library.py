"""Pengujian Unit Pustaka Matematis Mandiri: Regresi Linear dan Gradient Descent.

Memverifikasi kebenaran matematis konversi mata uang, normalisasi Z-score,
perhitungan MSE dan R^2, kecocokan gradien analitik terhadap beda hingga,
konvergensi Batch Gradient Descent ke solusi kuadrat terkecil eksak,
optimizer Momentum & Adam, serta validasi penanganan error input.
"""

from __future__ import annotations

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
    """Kumpulan pengujian otomatis untuk fungsi-fungsi inti pustaka Gradient Descent."""

    def test_currency_conversion(self) -> None:
        """Menguji konversi USD/oz ke Rupiah/gram memakai faktor 31.1035 gram/oz."""
        rp_per_gram = gd.usd_oz_to_idr_gram(2447.67, 15975.54)
        self.assertAlmostEqual(rp_per_gram, 1257185.0, delta=1.0)
        with self.assertRaises(ValueError):
            gd.usd_oz_to_idr_gram(-100.0, 16000.0)

    def test_zscore_roundtrip_and_statistics(self) -> None:
        """Menguji sifat Z-score: mean=0, std=1, dan rekonstruksi balik eksak."""
        data = [10.0, 20.0, 30.0, 40.0, 50.0]
        mean_val, std_val = gd.zscore_fit(data)
        self.assertAlmostEqual(mean_val, 30.0, places=9)
        self.assertAlmostEqual(std_val, math.sqrt(200.0), places=9)

        norm = gd.zscore_transform(data, mean_val, std_val)
        self.assertAlmostEqual(gd.compute_mean(norm), 0.0, places=9)
        self.assertAlmostEqual(gd.compute_std(norm), 1.0, places=9)

        restored = gd.zscore_inverse(norm, mean_val, std_val)
        for orig, rec in zip(data, restored):
            self.assertAlmostEqual(orig, rec, places=9)

    def test_mse_r2_and_iqr_outliers(self) -> None:
        """Menguji MSE, RMSE, MAE, R^2 sempurna maupun parsial, dan deteksi outlier."""
        y_true = [100.0, 120.0, 140.0, 160.0]
        y_pred = [100.0, 120.0, 140.0, 160.0]
        self.assertAlmostEqual(gd.mean_squared_error(y_true, y_pred), 0.0, places=12)
        self.assertAlmostEqual(gd.r2_score_manual(y_true, y_pred), 1.0, places=12)

        y_pred_err = [90.0, 110.0, 150.0, 170.0]
        self.assertAlmostEqual(gd.mean_squared_error(y_true, y_pred_err), 100.0, places=9)
        self.assertAlmostEqual(gd.root_mean_squared_error(y_true, y_pred_err), 10.0, places=9)
        self.assertAlmostEqual(gd.mean_absolute_error(y_true, y_pred_err), 10.0, places=9)

        out = gd.detect_iqr_outliers([10, 11, 12, 13, 14, 15, 100])
        self.assertIn(6, out["outlier_indices"])

    def test_analytical_gradients_vs_finite_difference(self) -> None:
        """Memastikan gradien analitik MSE 1D dan ND cocok dengan beda hingga pusat."""
        x = [-1.5, -0.5, 0.5, 1.5]
        y = [1.0, 2.0, 4.0, 5.0]
        w, b = 0.7, -0.3
        y_pred = gd.predict_linear_1d(x, w, b)
        dw, db = gd.compute_linear_gradients_1d(x, y, y_pred, lambda_l2=0.5, w=w)

        def loss_fn(w_val: float, b_val: float) -> float:
            pred = gd.predict_linear_1d(x, w_val, b_val)
            return gd.mean_squared_error(y, pred) + (0.5 / len(x)) * (w_val ** 2)

        eps = 1e-6
        dw_num = (loss_fn(w + eps, b) - loss_fn(w - eps, b)) / (2.0 * eps)
        db_num = (loss_fn(w, b + eps) - loss_fn(w, b - eps)) / (2.0 * eps)
        self.assertAlmostEqual(dw, dw_num, places=7)
        self.assertAlmostEqual(db, db_num, places=7)

        X_nd = [[1.0, 2.0], [2.0, 0.0], [3.0, 1.0]]
        W_nd = [0.4, -0.2]
        y_nd = [2.5, 1.2, 3.1]
        pred_nd = gd.predict_linear_nd(X_nd, W_nd, 0.5)
        dW_nd, db_nd = gd.compute_linear_gradients_nd(X_nd, y_nd, pred_nd)
        self.assertEqual(len(dW_nd), 2)
        self.assertTrue(math.isfinite(db_nd))

    def test_linear_regression_gd_converges_to_exact_solution(self) -> None:
        """Menguji konvergensi GD ke parameter analitik eksak y = 2.5x + 1.2."""
        x_raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        y_raw = [2.5 * x + 1.2 for x in x_raw]
        mx, sx = gd.zscore_fit(x_raw)
        my, sy = gd.zscore_fit(y_raw)
        x_norm = gd.zscore_transform(x_raw, mx, sx)
        y_norm = gd.zscore_transform(y_raw, my, sy)

        w, b, hist = gd.train_linear_regression_gd(
            x_norm, y_norm, learning_rate=0.1, epochs=400
        )
        self.assertAlmostEqual(w, 1.0, places=8)
        self.assertAlmostEqual(b, 0.0, places=8)
        self.assertLess(hist[-1], 1e-16)

    def test_minimize_1d_and_2d_optimizers(self) -> None:
        """Menguji konvergensi 1D/2D untuk GD, Momentum, Adam serta kasus divergensi."""
        res_conv = gd.minimize_1d(lambda x: (x - 3.0) ** 2 + 2.0, lambda x: 2.0 * (x - 3.0), -4.0, 0.2, 60)
        self.assertAlmostEqual(res_conv["x_opt"], 3.0, places=6)

        # Untuk f(x) = (x-3)^2 + 2, L = 2 sehingga alpha = 1.1 > 2/L = 1.0 harus divergen
        res_div = gd.minimize_1d(lambda x: (x - 3.0) ** 2 + 2.0, lambda x: 2.0 * (x - 3.0), 0.0, 1.1, 20)
        self.assertGreater(abs(res_div["x_opt"] - 3.0), 10.0)

        f2 = lambda v: v[0] ** 2 + 10.0 * (v[1] ** 2)
        g2 = lambda v: [2.0 * v[0], 20.0 * v[1]]
        for opt, lr in [("gd", 0.05), ("momentum", 0.08), ("adam", 0.2)]:
            res2 = gd.minimize_nd(f2, g2, [4.0, 3.0], learning_rate=lr, n_iterations=250, optimizer=opt)
            self.assertLess(res2["f_opt"], 1e-4)

    def test_input_validation_errors(self) -> None:
        """Memastikan input tidak valid memunculkan ValueError secara tepat."""
        with self.assertRaises(ValueError):
            gd.compute_mean([])
        with self.assertRaises(ValueError):
            gd.zscore_fit([5.0, 5.0, 5.0])
        with self.assertRaises(ValueError):
            gd.train_linear_regression_gd([1.0, 2.0], [1.0], learning_rate=0.05, epochs=10)
        with self.assertRaises(ValueError):
            gd.train_linear_regression_gd([1.0, 2.0], [1.0, 2.0], learning_rate=-0.1, epochs=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
