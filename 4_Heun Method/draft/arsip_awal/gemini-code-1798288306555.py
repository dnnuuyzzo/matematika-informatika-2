import numpy as np


def compute_error_metrics(x_num: np.ndarray, x_ref: np.ndarray) -> dict:
    diff = x_num - x_ref
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    max_err = float(np.max(np.abs(diff)))
    # Masking untuk menghindari ledakan rel-error di sekitar zero-crossing
    mask = np.abs(x_ref) > 0.05 * np.max(np.abs(x_ref))
    masked_mape = float(np.mean(np.abs(diff[mask] / x_ref[mask])) * 100.0) if np.any(mask) else np.nan
    return {"rmse": rmse, "mae": mae, "max_err": max_err, "masked_mape_pct": masked_mape}