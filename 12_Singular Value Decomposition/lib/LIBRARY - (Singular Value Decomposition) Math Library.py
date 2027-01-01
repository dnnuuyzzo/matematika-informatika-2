import math
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image

Matrix = List[List[float]]
Vector = List[float]


def transpose(A: Matrix) -> Matrix:
    if not A or not A[0]:
        return []
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def multiply(A: Matrix, B: Matrix) -> Matrix:
    if not A or not B or len(A[0]) != len(B):
        raise ValueError("Dimensi matriks tidak kompatibel untuk perkalian.")
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row_a, col_b)) for col_b in Bt] for row_a in A]


def multiply_matrix_vector(A: Matrix, v: Vector) -> Vector:
    if not A or len(A[0]) != len(v):
        raise ValueError("Dimensi matriks dan vektor tidak kompatibel.")
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def dot(v1: Vector, v2: Vector) -> float:
    return sum(a * b for a, b in zip(v1, v2))


def norm(v: Vector) -> float:
    return math.sqrt(dot(v, v))


def normalize(v: Vector) -> Vector:
    n = norm(v)
    return [x / n for x in v] if n > 0 else [0.0] * len(v)


def subtract_vectors(v1: Vector, v2: Vector) -> Vector:
    return [a - b for a, b in zip(v1, v2)]


def scalar_multiply(scalar: float, v: Vector) -> Vector:
    return [scalar * x for x in v]


def cross_product(v1: Vector, v2: Vector) -> Vector:
    return [
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0],
    ]


def eigen_2x2(M: Matrix) -> Tuple[List[float], List[Vector]]:
    a, b, c, d = M[0][0], M[0][1], M[1][0], M[1][1]
    trace = a + d
    disc = math.sqrt(max(0.0, trace * trace - 4.0 * (a * d - b * c)))
    l1, l2 = (trace + disc) / 2.0, (trace - disc) / 2.0

    def get_vec(lam: float) -> Vector:
        a11, a12, a21, a22 = a - lam, b, c, d - lam
        if abs(a11) > abs(a21):
            v = [1.0, -a11 / a12] if abs(a12) > 1e-12 else ([1.0, 0.0] if abs(a11) < 1e-12 else [-a12, a11])
        else:
            v = [-a22 / a21, 1.0] if abs(a21) > 1e-12 and abs(a22) > 1e-12 else ([0.0, 1.0] if abs(a21) < 1e-12 and abs(a22) < 1e-12 else [1.0, 0.0])
        return normalize(v)

    v1 = get_vec(l1)
    v2 = get_vec(l2)
    if abs(dot(v1, v2)) > 1e-10:
        v2 = normalize(subtract_vectors(v2, scalar_multiply(dot(v2, v1), v1)))
    return [l1, l2], [v1, v2]


def eigen_decomposition_symmetric(M: Matrix, max_iter: int = 100, tol: float = 1e-10) -> Tuple[List[float], List[Vector]]:
    n = len(M)
    A = [row[:] for row in M]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_iter):
        Q = [[0.0] * n for _ in range(n)]
        R = [[0.0] * n for _ in range(n)]
        for j in range(n):
            v = [A[i][j] for i in range(n)]
            for i in range(j):
                q_col = [Q[k][i] for k in range(n)]
                R[i][j] = sum(q_col[k] * A[k][j] for k in range(n))
                v = subtract_vectors(v, scalar_multiply(R[i][j], q_col))
            R[j][j] = norm(v)
            for k in range(n):
                Q[k][j] = v[k] / R[j][j] if R[j][j] > tol else (1.0 if k == j else 0.0)
        A = multiply(R, Q)
        V = multiply(V, Q)
        if max((abs(A[i][j]) for i in range(n) for j in range(n) if i != j), default=0.0) < tol:
            break

    return [A[i][i] for i in range(n)], [[V[i][j] for i in range(n)] for j in range(n)]


def svd_2x3(A: Matrix) -> Tuple[Matrix, Matrix, Matrix]:
    if len(A) != 2 or len(A[0]) != 3:
        raise ValueError("Input harus berupa matriks 2x3.")
    AT = transpose(A)
    lambdas, vectors = eigen_2x2(multiply(A, AT))
    U = [[vectors[0][0], vectors[1][0]], [vectors[0][1], vectors[1][1]]]
    Sigma = [[math.sqrt(max(0.0, lambdas[0])), 0.0, 0.0], [0.0, math.sqrt(max(0.0, lambdas[1])), 0.0]]

    V_cols = []
    for i in range(2):
        vi_raw = multiply(AT, [[U[0][i]], [U[1][i]]])
        vi = normalize([x[0] for x in vi_raw])
        V_cols.append(vi)
    V_cols.append(normalize(cross_product(V_cols[0], V_cols[1])))
    return U, Sigma, transpose(V_cols)


def svd_manual_general(A: Matrix, max_iter: int = 100, tol: float = 1e-10) -> Tuple[Matrix, List[float], Matrix]:
    m, n = len(A), len(A[0])
    AT = transpose(A)

    def complete_basis(cols: List[Vector], dim: int) -> List[Vector]:
        while len(cols) < dim:
            for k in range(dim):
                cand = [1.0 if j == k else 0.0 for j in range(dim)]
                for uc in cols:
                    cand = subtract_vectors(cand, scalar_multiply(dot(cand, uc), uc))
                if norm(cand) > tol:
                    cols.append(normalize(cand))
                    break
            else:
                cols.append([0.0] * dim)
        return cols

    if n <= m:
        eigvals, vecs = eigen_decomposition_symmetric(multiply(AT, A), max_iter, tol)
        pairs = sorted(zip([math.sqrt(max(0.0, v)) for v in eigvals], vecs), key=lambda p: p[0], reverse=True)
        svals = [p[0] for p in pairs]
        V_cols = [p[1] for p in pairs]
        U_cols = [normalize([x / s for x in multiply_matrix_vector(A, v)]) if s > tol else [0.0] * m for s, v in zip(svals, V_cols)]
        U_cols = complete_basis(U_cols, m)
    else:
        eigvals, vecs = eigen_decomposition_symmetric(multiply(A, AT), max_iter, tol)
        pairs = sorted(zip([math.sqrt(max(0.0, v)) for v in eigvals], vecs), key=lambda p: p[0], reverse=True)
        svals = [p[0] for p in pairs]
        U_cols = [p[1] for p in pairs]
        V_cols = [normalize([x / s for x in multiply_matrix_vector(AT, u)]) if s > tol else [0.0] * n for s, u in zip(svals, U_cols)]
        V_cols = complete_basis(V_cols, n)

    return transpose(U_cols), svals, V_cols


def reconstruct_svd(U: Matrix, singular_values: List[float], VT: Matrix) -> Matrix:
    m, n = len(U), len(VT[0])
    r = min(len(singular_values), len(U[0]), len(VT))
    return [[sum(U[i][k] * singular_values[k] * VT[k][j] for k in range(r)) for j in range(n)] for i in range(m)]


def frobenius_norm(A: Matrix) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))


def _complete_orthonormal_basis_complex(cols: np.ndarray, dim: int, tol: float = 1e-12) -> np.ndarray:
    basis = [cols[:, i] for i in range(cols.shape[1])]
    for k in range(dim):
        if len(basis) >= dim:
            break
        v = np.zeros(dim, dtype=complex)
        v[k] = 1.0
        for u in basis:
            v = v - np.vdot(u, v) * u
        nrm = float(np.sqrt(np.real(np.vdot(v, v))))
        if nrm > tol:
            basis.append(v / nrm)
    return np.column_stack(basis)


def complex_svd(A: np.ndarray, full_matrices: bool = True, max_sweeps: int = 30, tol: float = 1e-13) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-sided complex Jacobi SVD untuk matriks kompleks berukuran kecil-menengah."""
    A_arr = np.asarray(A, dtype=complex)
    m, n = A_arr.shape
    transposed = m < n
    W = A_arr.conj().T.copy() if transposed else A_arr.copy()
    rows, cols = W.shape
    V = np.eye(cols, dtype=complex)

    for _ in range(max_sweeps):
        converged = True
        for p in range(cols - 1):
            for q in range(p + 1, cols):
                wp, wq = W[:, p].copy(), W[:, q].copy()
                alpha = float(np.real(np.vdot(wp, wp)))
                beta = float(np.real(np.vdot(wq, wq)))
                gamma = np.vdot(wp, wq)
                abs_g = abs(gamma)
                if abs_g <= tol * math.sqrt(max(alpha * beta, 1e-30)):
                    continue
                converged = False
                phase = gamma / abs_g
                tau = (beta - alpha) / (2.0 * abs_g)
                t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0.0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                s_c = s * phase
                s_conj = s * np.conj(phase)

                W[:, p] = c * wp - s_conj * wq
                W[:, q] = s_c * wp + c * wq
                vp, vq = V[:, p].copy(), V[:, q].copy()
                V[:, p] = c * vp - s_conj * vq
                V[:, q] = s_c * vp + c * vq
        if converged:
            break

    s_vals = np.array([float(np.sqrt(np.real(np.vdot(W[:, j], W[:, j])))) for j in range(cols)], dtype=float)
    order = np.argsort(s_vals)[::-1]
    s_vals = s_vals[order]
    V = V[:, order]
    W = W[:, order]

    u_cols = []
    for j in range(cols):
        if s_vals[j] > tol:
            u_cols.append(W[:, j] / s_vals[j])
    U_thin = np.column_stack(u_cols) if u_cols else np.zeros((rows, 0), dtype=complex)
    U_full = _complete_orthonormal_basis_complex(U_thin, rows)

    if transposed:
        U_out, VH_out = V, U_full.conj().T
        if not full_matrices:
            U_out = U_out[:, :m]
            VH_out = VH_out[:m, :]
        return U_out, s_vals, VH_out

    U_out = U_full if full_matrices else U_full[:, :cols]
    VH_out = V.conj().T
    return U_out, s_vals, VH_out


def moore_penrose_pinv(A: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    m, n = A.shape
    U, s, VH = complex_svd(A, full_matrices=True)
    S_plus = np.zeros((n, m), dtype=complex)
    for i, val in enumerate(s):
        if val > rcond:
            S_plus[i, i] = 1.0 / val
    return VH.conj().T @ S_plus @ U.conj().T


def least_squares_solution(A: np.ndarray, b: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    return moore_penrose_pinv(A, rcond) @ b


def verify_svd_properties(A: np.ndarray, tol: float = 1e-10) -> Dict[str, float | bool]:
    m, n = A.shape
    U, s, VH = complex_svd(A, full_matrices=True)
    V = VH.conj().T
    Sigma = np.zeros((m, n), dtype=complex)
    for i, val in enumerate(s):
        Sigma[i, i] = val
    recon_err = float(np.linalg.norm(A - U @ Sigma @ VH))
    u_err = float(np.linalg.norm(U.conj().T @ U - np.eye(m)))
    v_err = float(np.linalg.norm(V.conj().T @ V - np.eye(n)))
    return {
        "reconstruction_error": recon_err,
        "U_unitary_error": u_err,
        "V_unitary_error": v_err,
        "passed": recon_err < tol and u_err < tol and v_err < tol,
    }


def load_image_grayscale(path: str) -> Tuple[np.ndarray, Tuple[int, int]]:
    img = Image.open(path)
    return np.array(img.convert("L"), dtype=np.float64), img.size


def compress_image_svd(image: np.ndarray, k: int) -> Tuple[np.ndarray, Dict]:
    m, n = image.shape
    k = min(k, min(m, n))
    U, s, VT = np.linalg.svd(image, full_matrices=False)
    comp = np.clip((U[:, :k] * s[:k]) @ VT[:k, :], 0.0, 255.0)
    orig_el = m * n
    comp_el = k * (m + n + 1)
    return comp, {
        "rank_k": k,
        "singular_values_all": s,
        "compression_ratio": comp_el / orig_el,
        "storage_savings_percent": (1.0 - comp_el / orig_el) * 100.0,
        "relative_error": float(np.linalg.norm(image - comp, "fro") / np.linalg.norm(image, "fro")),
    }


def energy_cumulative(singular_values: np.ndarray) -> np.ndarray:
    energy = singular_values ** 2
    return np.cumsum(energy) / np.sum(energy) * 100.0
