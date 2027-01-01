"""Library perhitungan Finite Element Method (FEM) konduksi panas 2D."""

import math
import numpy as np


def triangle_area_and_gradients(p1, p2, p3):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    two_a = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(two_a)
    if area < 1e-12:
        raise ValueError("Elemen segitiga degeneratif (luas mendekati nol).")
    if two_a < 0:
        x2, y2, x3, y3 = x3, y3, x2, y2
    b = [y2 - y3, y3 - y1, y1 - y2]
    c = [x3 - x2, x1 - x3, x2 - x1]
    return area, b, c


def element_stiffness_2d(p1, p2, p3, k=1.0):
    area, b, c = triangle_area_and_gradients(p1, p2, p3)
    inv_2a = 1.0 / (2.0 * area)
    B = np.array([
        [b[0] * inv_2a, b[1] * inv_2a, b[2] * inv_2a],
        [c[0] * inv_2a, c[1] * inv_2a, c[2] * inv_2a],
    ])
    return k * area * (B.T @ B)


def gen_xy(nx, ny, r_inner=1.0, r_outer=2.0):
    coords = []
    for j in range(1, ny + 1):
        theta = (j - 1) * (math.pi / (4.0 * (ny - 1)))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        r_max = r_outer / cos_t
        for i in range(1, nx + 1):
            r = r_inner + (r_max - r_inner) * (i - 1) / (nx - 1) if nx > 1 else r_inner
            coords.append([r * cos_t, r * sin_t])
    return np.array(coords, dtype=float)


def gen_nod(nx, ny):
    elements = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n1 = j * nx + i
            n2 = n1 + 1
            n3 = n1 + nx
            n4 = n3 + 1
            elements.append([n3, n1, n4])
            elements.append([n2, n4, n1])
    return np.array(elements, dtype=int)


def assemble_global_stiffness(coords, elements, k=1.0):
    n_nodes = coords.shape[0]
    A = np.zeros((n_nodes, n_nodes), dtype=float)
    F = np.zeros(n_nodes, dtype=float)
    for elem in elements:
        ke = element_stiffness_2d(tuple(coords[elem[0]]), tuple(coords[elem[1]]), tuple(coords[elem[2]]), k=k)
        for il, ig in enumerate(elem):
            for jl, jg in enumerate(elem):
                A[ig, jg] += ke[il, jl]
    return A, F


def solve_linear_gauss(A, b, tol=1e-12):
    """Menyelesaikan Ax = b memakai Eliminasi Gauss dengan partial pivoting."""
    n = len(b)
    M = np.hstack([np.asarray(A, dtype=float), np.asarray(b, dtype=float).reshape(n, 1)])
    for i in range(n):
        piv = i + int(np.argmax(np.abs(M[i:, i])))
        if abs(M[piv, i]) < tol:
            raise ValueError(f"Pivot kolom ke-{i + 1} mendekati nol.")
        if piv != i:
            M[[i, piv]] = M[[piv, i]]
        for r in range(i + 1, n):
            factor = M[r, i] / M[i, i]
            M[r, i:] -= factor * M[i, i:]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, n] - np.dot(M[i, i + 1 : n], x[i + 1 : n])) / M[i, i]
    return x


def solve_fem(coords, elements, bc_nodes, bc_values, k=1.0):
    A, F = assemble_global_stiffness(coords, elements, k=k)
    for node, val in zip(bc_nodes, bc_values):
        A[node, :] = 0.0
        A[node, node] = 1.0
        F[node] = val
    return solve_linear_gauss(A, F)
