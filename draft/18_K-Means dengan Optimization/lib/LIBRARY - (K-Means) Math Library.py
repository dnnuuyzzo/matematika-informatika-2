from __future__ import annotations

import numpy as np


def euclidean_distance(x, c) -> float:
    x_arr, c_arr = np.asarray(x, dtype=float), np.asarray(c, dtype=float)
    return float(np.sqrt(np.sum((x_arr - c_arr) ** 2)))


def pairwise_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    c_arr = np.asarray(centroids, dtype=float)
    return np.sqrt(((X_arr[:, None, :] - c_arr[None, :, :]) ** 2).sum(axis=2))


class StandardScalerScratch:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerScratch":
        X_arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X_arr, axis=0)
        self.std_ = np.std(X_arr, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        safe_std = np.where(self.std_ == 0, 1.0, self.std_)
        return (np.asarray(X, dtype=float) - self.mean_) / safe_std

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        return np.asarray(X_scaled, dtype=float) * self.std_ + self.mean_


def initialize_centroids(X: np.ndarray, k: int, init: str = "kmeans++", random_state: int = 42) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    X_arr = np.asarray(X, dtype=float)
    if init != "kmeans++":
        return X_arr[rng.choice(len(X_arr), size=k, replace=False)].copy()

    centroids = [X_arr[int(rng.integers(0, len(X_arr)))].copy()]
    for _ in range(1, k):
        d2 = np.min(pairwise_distances(X_arr, np.array(centroids)) ** 2, axis=1)
        probs = d2 / np.sum(d2) if np.sum(d2) > 0 else np.full(len(X_arr), 1.0 / len(X_arr))
        idx = int(rng.choice(len(X_arr), p=probs))
        centroids.append(X_arr[idx].copy())
    return np.array(centroids, dtype=float)


def hitung_wcss(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    return float(sum(np.sum((X[labels == j] - centroids[j]) ** 2) for j in range(len(centroids))))


class KMeansScratch:
    def __init__(self, k: int = 3, max_iter: int = 100, tol: float = 1e-4, init: str = "kmeans++", random_state: int = 42):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state
        self.centroids: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.wcss_: float = float("inf")
        self.history: list[dict] = []

    def fit(self, X: np.ndarray) -> "KMeansScratch":
        X_arr = np.asarray(X, dtype=float)
        self.centroids = initialize_centroids(X_arr, self.k, init=self.init, random_state=self.random_state)
        self.history = []

        for it in range(1, self.max_iter + 1):
            self.labels_ = pairwise_distances(X_arr, self.centroids).argmin(axis=1).astype(int)
            self.wcss_ = hitung_wcss(X_arr, self.labels_, self.centroids)
            new_c = np.array([
                np.mean(X_arr[self.labels_ == j], axis=0) if np.any(self.labels_ == j) else self.centroids[j]
                for j in range(self.k)
            ])
            shift = float(np.max(np.linalg.norm(new_c - self.centroids, axis=1)))
            self.history.append({"iterasi": it, "wcss": self.wcss_, "geser": shift})
            self.centroids = new_c
            if shift < self.tol:
                break

        self.labels_ = pairwise_distances(X_arr, self.centroids).argmin(axis=1).astype(int)
        self.wcss_ = hitung_wcss(X_arr, self.labels_, self.centroids)
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    X_arr, lbls = np.asarray(X, dtype=float), np.asarray(labels)
    uniq = np.unique(lbls)
    if len(uniq) < 2:
        return float("nan")
    dist = pairwise_distances(X_arr, X_arr)
    scores = []
    for i in range(len(X_arr)):
        mask = lbls == lbls[i]
        a = float(np.sum(dist[i, mask]) / max(int(np.sum(mask)) - 1, 1)) if np.sum(mask) > 1 else 0.0
        b = min(float(dist[i, lbls == u].mean()) for u in uniq if u != lbls[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def davies_bouldin_score(X: np.ndarray, labels: np.ndarray) -> float:
    X_arr, lbls = np.asarray(X, dtype=float), np.asarray(labels)
    uniq = np.unique(lbls)
    k = len(uniq)
    if k < 2:
        return float("nan")
    centroids = np.array([X_arr[lbls == u].mean(axis=0) for u in uniq])
    spread = np.array([np.linalg.norm(X_arr[lbls == u] - centroids[idx], axis=1).mean() for idx, u in enumerate(uniq)])
    db = 0.0
    for i in range(k):
        db += max(
            (spread[i] + spread[j]) / max(euclidean_distance(centroids[i], centroids[j]), 1e-12)
            for j in range(k) if j != i
        )
    return float(db / k)


def calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    X_arr, lbls = np.asarray(X, dtype=float), np.asarray(labels)
    uniq = np.unique(lbls)
    k, n = len(uniq), len(X_arr)
    if k < 2 or k == n:
        return float("nan")
    g_mean = X_arr.mean(axis=0)
    B = sum(np.sum(lbls == u) * np.sum((X_arr[lbls == u].mean(axis=0) - g_mean) ** 2) for u in uniq)
    W = sum(float(np.sum((X_arr[lbls == u] - X_arr[lbls == u].mean(axis=0)) ** 2)) for u in uniq)
    return float((B / (k - 1)) / (W / (n - k))) if W > 0 else float("inf")
