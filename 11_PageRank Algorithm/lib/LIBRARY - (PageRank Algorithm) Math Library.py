"""Library perhitungan Algoritma PageRank, Personalized PageRank, dan HITS."""

import math
import numpy as np


def build_stochastic_matrix(adjacency, fix_dangling=True):
    adj = np.asarray(adjacency, dtype=float)
    n = adj.shape[0]
    row_sums = adj.sum(axis=1)
    stochastic = np.zeros_like(adj, dtype=float)
    for i in range(n):
        if row_sums[i] > 0:
            stochastic[i] = adj[i] / row_sums[i]
        elif fix_dangling:
            stochastic[i] = 1.0 / n
    return stochastic


def build_google_matrix(stochastic, damping=0.85):
    n = stochastic.shape[0]
    return damping * stochastic + (1.0 - damping) / n


def power_iteration(google_matrix, max_iter=100, tol=1e-8):
    n = google_matrix.shape[0]
    scores = np.full(n, 1.0 / n, dtype=float)
    history = [scores.copy()]
    residuals = []

    for it in range(1, max_iter + 1):
        new_scores = scores @ google_matrix
        diff = float(np.abs(new_scores - scores).sum())
        residuals.append(diff)
        history.append(new_scores.copy())
        scores = new_scores
        if diff < tol:
            return scores, it, residuals, np.array(history)

    return scores, max_iter, residuals, np.array(history)


def pagerank_flexible(adj, damping=0.85, tol=1e-8, max_iter=200, personalization=None, use_teleportation=True, fix_dangling=True):
    adj_arr = np.asarray(adj, dtype=float)
    n = adj_arr.shape[0]
    out_deg = adj_arr.sum(axis=1)
    dangling = out_deg == 0
    stochastic = build_stochastic_matrix(adj_arr, fix_dangling=fix_dangling)

    if personalization is None:
        restart = np.full(n, 1.0 / n, dtype=float)
    else:
        p = np.asarray(personalization, dtype=float)
        restart = p / p.sum()

    vec = np.full(n, 1.0 / n, dtype=float)
    residuals = []
    for it in range(1, max_iter + 1):
        dangling_mass = float(vec[dangling].sum()) if fix_dangling else 0.0
        if use_teleportation:
            next_vec = damping * (vec @ stochastic) + (damping * dangling_mass + (1.0 - damping)) * restart
        else:
            next_vec = vec @ stochastic + dangling_mass * restart
        diff = float(np.abs(next_vec - vec).sum())
        residuals.append(diff)
        vec = next_vec
        if diff < tol:
            return vec, it, residuals
    return vec, max_iter, residuals


def hits_authority(adj, max_iter=100, tol=1e-8):
    adj_arr = np.asarray(adj, dtype=float)
    n = adj_arr.shape[0]
    auth = np.ones(n, dtype=float)
    for _ in range(max_iter):
        hub = adj_arr @ auth
        hn = float(np.linalg.norm(hub))
        if hn > 0:
            hub /= hn
        auth_next = adj_arr.T @ hub
        an = float(np.linalg.norm(auth_next))
        if an > 0:
            auth_next /= an
        if float(np.abs(auth_next - auth).sum()) < tol:
            auth = auth_next
            break
        auth = auth_next
    total = float(auth.sum())
    return auth / total if total > 0 else np.full(n, 1.0 / n)


def in_degree_centrality(adj):
    adj_arr = np.asarray(adj, dtype=float)
    in_deg = adj_arr.sum(axis=0)
    total = float(in_deg.sum())
    return in_deg / total if total > 0 else np.full(adj_arr.shape[0], 1.0 / adj_arr.shape[0])


def shannon_entropy(probs):
    total = float(np.sum(probs))
    if total <= 0:
        return 0.0
    p = np.asarray(probs, dtype=float) / total
    return -sum(float(v) * math.log2(float(v)) for v in p if v > 1e-15)
