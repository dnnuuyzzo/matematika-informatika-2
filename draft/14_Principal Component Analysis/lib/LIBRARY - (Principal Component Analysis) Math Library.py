import math
from typing import List, Tuple
import numpy as np
import pandas as pd


class MatrixMath:
    @staticmethod
    def mean(X: np.ndarray, axis: int = 0) -> np.ndarray:
        return np.mean(X, axis=axis)

    @staticmethod
    def std_sample(X: np.ndarray, axis: int = 0) -> np.ndarray:
        return np.std(X, axis=axis, ddof=1)

    @staticmethod
    def center(X: np.ndarray) -> np.ndarray:
        return X - X.mean(axis=0)

    @staticmethod
    def covariance_matrix(X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        Xc = MatrixMath.center(X)
        return (Xc.T @ Xc) / (n - 1) if n > 1 else np.zeros((X.shape[1], X.shape[1]))

    @staticmethod
    def correlation_matrix(X: np.ndarray) -> np.ndarray:
        cov = MatrixMath.covariance_matrix(X)
        std = MatrixMath.std_sample(X, axis=0)
        outer = np.outer(std, std)
        outer[outer == 0] = 1.0
        return cov / outer

    @staticmethod
    def zscore(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = X.mean(axis=0)
        s = MatrixMath.std_sample(X, axis=0)
        s_safe = np.where(s == 0, 1.0, s)
        return (X - m) / s_safe, m, s_safe

    @staticmethod
    def winsorize_iqr(X: np.ndarray, factor: float = 1.5) -> np.ndarray:
        Xw = X.copy().astype(float)
        for j in range(Xw.shape[1]):
            col = Xw[:, j]
            q1, q3 = np.percentile(col, 25), np.percentile(col, 75)
            iqr = q3 - q1
            Xw[:, j] = np.clip(col, q1 - factor * iqr, q3 + factor * iqr)
        return Xw

    @staticmethod
    def jacobi_eigen_symmetric(M: np.ndarray, max_sweeps: int = 40, tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
        """Dekomposisi eigen matriks simetris dengan metode rotasi Jacobi."""
        n = M.shape[0]
        A = M.astype(float).copy()
        V = np.eye(n, dtype=float)
        max_rotations = max_sweeps * max(1, (n * (n - 1)) // 2)
        for _ in range(max_rotations):
            off = np.abs(A)
            np.fill_diagonal(off, 0.0)
            p, q = np.unravel_index(np.argmax(off), A.shape)
            if off[p, q] < tol:
                break
            if p > q:
                p, q = q, p
            app, aqq, apq = A[p, p], A[q, q], A[p, q]
            tau = (aqq - app) / (2.0 * apq)
            t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0 else 1.0
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c

            A[p, p] = app - t * apq
            A[q, q] = aqq + t * apq
            A[p, q] = A[q, p] = 0.0
            for r in range(n):
                if r != p and r != q:
                    arp, arq = A[r, p], A[r, q]
                    A[r, p] = A[p, r] = c * arp - s * arq
                    A[r, q] = A[q, r] = s * arp + c * arq

            vp = V[:, p].copy()
            vq = V[:, q].copy()
            V[:, p] = c * vp - s * vq
            V[:, q] = s * vp + c * vq

        evals = np.diag(A).copy()
        idx = np.argsort(evals)[::-1]
        return evals[idx], V[:, idx]

    @staticmethod
    def eigendecomposition(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cov = MatrixMath.covariance_matrix(X)
        return MatrixMath.jacobi_eigen_symmetric(cov)

    @staticmethod
    def pca_transform(X: np.ndarray, n_components: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """PCA berbasis dekomposisi eigen matriks kovarians (tanpa fungsi PCA/SVD eksternal)."""
        Xc = MatrixMath.center(X)
        evals, evecs = MatrixMath.eigendecomposition(X)
        evals = np.maximum(evals, 0.0)
        components = evecs[:, :n_components].T
        transformed = Xc @ components.T
        total_var = float(np.sum(evals))
        evr = evals / total_var if total_var > 0 else np.zeros_like(evals)
        return transformed, components, evals, evr

    @staticmethod
    def kmeans(
        X: np.ndarray,
        k: int,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_init: int = 10,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        rng = np.random.RandomState(random_state)
        X_sq = np.sum(X * X, axis=1, keepdims=True)
        best_inertia, best_labels, best_centroids = np.inf, None, None

        for _ in range(n_init):
            centroids = X[rng.permutation(X.shape[0])[:k]].copy()
            for _ in range(max_iter):
                c_sq = np.sum(centroids * centroids, axis=1)
                dist2 = np.maximum(X_sq + c_sq - 2.0 * (X @ centroids.T), 0.0)
                labels = np.argmin(dist2, axis=1)
                new_centroids = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i] for i in range(k)])
                if np.max(np.abs(new_centroids - centroids)) < tol:
                    centroids = new_centroids
                    break
                centroids = new_centroids

            c_sq = np.sum(centroids * centroids, axis=1)
            dist2 = np.maximum(X_sq + c_sq - 2.0 * (X @ centroids.T), 0.0)
            labels = np.argmin(dist2, axis=1)
            inertia = float(np.sum(np.min(dist2, axis=1)))
            if inertia < best_inertia:
                best_inertia, best_labels, best_centroids = inertia, labels, centroids
        return best_labels, best_centroids, best_inertia

    @staticmethod
    def davies_bouldin_score(X: np.ndarray, labels: np.ndarray) -> float:
        unique = np.unique(labels)
        k = len(unique)
        if k <= 1:
            return 0.0
        clusters = [X[labels == c] for c in unique]
        centroids = [c.mean(axis=0) for c in clusters]
        s = [float(np.mean(np.linalg.norm(c - cent, axis=1))) for c, cent in zip(clusters, centroids)]
        db = 0.0
        for i in range(k):
            db += max(((s[i] + s[j]) / np.linalg.norm(centroids[i] - centroids[j]) if np.linalg.norm(centroids[i] - centroids[j]) > 0 else 0.0) for j in range(k) if i != j)
        return float(db / k)

    @staticmethod
    def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
        n = X.shape[0]
        unique = np.unique(labels)
        if n < 2 or len(unique) <= 1:
            return 0.0
        X_sq = np.sum(X * X, axis=1, keepdims=True)
        dist = np.sqrt(np.maximum(X_sq + X_sq.T - 2.0 * (X @ X.T), 0.0))
        sil_sum = 0.0
        for i in range(n):
            li = labels[i]
            same_mask = labels == li
            cnt = int(np.sum(same_mask))
            a = float(np.sum(dist[i, same_mask]) / (cnt - 1)) if cnt > 1 else 0.0
            b = min(float(np.mean(dist[i, labels == lj])) for lj in unique if lj != li)
            sil_sum += (b - a) / max(a, b) if max(a, b) > 0 else 0.0
        return sil_sum / n

    @staticmethod
    def gap_statistic(
        X: np.ndarray,
        k_range=range(1, 11),
        n_refs: int = 10,
        random_state: int = 42,
    ) -> Tuple[List[int], np.ndarray, np.ndarray, int]:
        rng = np.random.RandomState(random_state)
        mins, maxs = X.min(axis=0), X.max(axis=0)
        gaps, sks = [], []

        for k in k_range:
            _, _, inertia = MatrixMath.kmeans(X, k, n_init=5, random_state=random_state)
            log_wk = math.log(max(inertia, 1e-10))
            ref_logs = np.array([
                math.log(max(MatrixMath.kmeans(rng.uniform(mins, maxs, size=X.shape), k, n_init=3, random_state=random_state + i)[2], 1e-10))
                for i in range(n_refs)
            ])
            gaps.append(float(np.mean(ref_logs) - log_wk))
            sks.append(float(np.std(ref_logs, ddof=1) * math.sqrt(1.0 + 1.0 / n_refs)))

        gaps_arr, sks_arr = np.array(gaps), np.array(sks)
        k_list = list(k_range)
        optimal_k = k_list[-1]
        for i in range(len(k_list) - 1):
            if gaps_arr[i] >= gaps_arr[i + 1] - sks_arr[i + 1]:
                optimal_k = k_list[i]
                break
        return k_list, gaps_arr, sks_arr, optimal_k


def load_wdbc() -> Tuple[pd.DataFrame, np.ndarray]:
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    return pd.DataFrame(data.data, columns=data.feature_names), data.target
