"""
Spherical-triangle quadrature and Fredholm kernel / regularization matrices.

Includes Numba-fused cylinder A assembly and sparse B construction.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from joblib import Parallel, delayed
from numba import jit
from scipy import sparse

from .mesh import cart_to_sph, spherical_triangle_area


KernelFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Quadrature point precomputation
# ---------------------------------------------------------------------------

def _recursive_quad_points(
    B: np.ndarray, N: int, points: list[tuple[np.ndarray, np.ndarray]]
) -> None:
    if N == 0:
        points.append((B.mean(axis=0), B.copy()))
        return
    b1, b2, b3 = B[0], B[1], B[2]
    m12 = 0.5 * (b1 + b2)
    m13 = 0.5 * (b1 + b3)
    m23 = 0.5 * (b2 + b3)
    _recursive_quad_points(np.vstack([b1, m12, m13]), N - 1, points)
    _recursive_quad_points(np.vstack([m12, b2, m23]), N - 1, points)
    _recursive_quad_points(np.vstack([m13, m23, b3]), N - 1, points)
    _recursive_quad_points(np.vstack([m13, m23, m12]), N - 1, points)


def precompute_triangle_quadrature(
    verts: np.ndarray, simp: np.ndarray, n_sub: int
) -> list[dict]:
    """Precompute quadrature nodes for every simplex."""
    leaf_bary: list[tuple[np.ndarray, np.ndarray]] = []
    _recursive_quad_points(np.eye(3), n_sub, leaf_bary)

    records = []
    for t in range(simp.shape[0]):
        idx = simp[t]
        V = verts[idx]
        phis, thetas, areas, barys = [], [], [], []
        for b_mean, B_leaf in leaf_bary:
            newV = B_leaf @ V
            c = newV.mean(axis=0)
            phi, theta = cart_to_sph(c[0], c[1], c[2])
            area = spherical_triangle_area(newV[0], newV[1], newV[2])
            phis.append(phi)
            thetas.append(theta)
            areas.append(area)
            barys.append(b_mean)
        records.append(
            {
                "indices": idx.astype(np.int64),
                "phi": np.asarray(phis, dtype=np.float64),
                "theta": np.asarray(thetas, dtype=np.float64),
                "area": np.asarray(areas, dtype=np.float64),
                "bary": np.asarray(barys, dtype=np.float64),
            }
        )
    return records


def pack_quad_records(records: list[dict]) -> tuple[np.ndarray, ...]:
    """Pack list-of-dicts quadrature into contiguous arrays for Numba."""
    nt = len(records)
    nq = records[0]["phi"].shape[0]
    indices = np.empty((nt, 3), dtype=np.int64)
    phi = np.empty((nt, nq), dtype=np.float64)
    theta = np.empty((nt, nq), dtype=np.float64)
    area = np.empty((nt, nq), dtype=np.float64)
    bary = np.empty((nt, nq, 3), dtype=np.float64)
    for t, rec in enumerate(records):
        indices[t] = rec["indices"]
        phi[t] = rec["phi"]
        theta[t] = rec["theta"]
        area[t] = rec["area"]
        bary[t] = rec["bary"]
    return indices, phi, theta, area, bary


def integrate_on_spherical_triangle(
    f: Callable,
    V: np.ndarray,
    W: np.ndarray,
    N: int,
) -> np.ndarray:
    """Trapezoidal recursive integration on a spherical triangle."""
    W = np.asarray(W, dtype=np.float64).reshape(3)

    def recursive(B: np.ndarray, depth: int) -> np.ndarray:
        if depth == 0:
            newV = B @ V
            newW = B @ W
            c = newV.mean(axis=0)
            phi, theta = cart_to_sph(c[0], c[1], c[2])
            f_cent = f(phi, theta, float(newW.mean()), B.mean(axis=0))
            area = spherical_triangle_area(newV[0], newV[1], newV[2])
            return np.asarray(f_cent, dtype=np.float64) * area
        b1, b2, b3 = B[0], B[1], B[2]
        m12 = 0.5 * (b1 + b2)
        m13 = 0.5 * (b1 + b3)
        m23 = 0.5 * (b2 + b3)
        val = recursive(np.vstack([b1, m12, m13]), depth - 1)
        val = val + recursive(np.vstack([m12, b2, m23]), depth - 1)
        val = val + recursive(np.vstack([m13, m23, b3]), depth - 1)
        val = val + recursive(np.vstack([m13, m23, m12]), depth - 1)
        return val

    return recursive(np.eye(3), N)


# ---------------------------------------------------------------------------
# Numba-fused cylinder / constant A assembly
# ---------------------------------------------------------------------------

@jit(nopython=True, fastmath=True, cache=True)
def _j1(x: float) -> float:
    if x == 0.0:
        return 0.0
    ax = abs(x)
    if ax < 8.0:
        y = x * x
        ans1 = x * (
            72362614232.0
            + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606)))))
        )
        ans2 = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (89965.84861 + y * (227.1267164 + y * 1.0))))
        return ans1 / ans2
    z = 8.0 / ax
    y = z * z
    xx = ax - 2.356194491
    ans1 = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))))
    ans2 = 0.04687499995 + y * (-0.200249054e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6)))
    ans = np.sqrt(0.636619772 / ax) * (np.cos(xx) * ans1 - z * np.sin(xx) * ans2)
    return ans if x > 0 else -ans


@jit(nopython=True, fastmath=True, cache=True)
def _jinc(x: float) -> float:
    if abs(x) < 1e-14:
        return 0.5
    return _j1(x) / x


@jit(nopython=True, fastmath=True, cache=True)
def _sinc(x: float) -> float:
    if abs(x) < 1e-14:
        return 1.0
    return np.sin(x) / x


@jit(nopython=True, fastmath=True, cache=True)
def _ff2(phi: float, theta: float, qx: float, qy: float, qz: float, R: float, L: float) -> float:
    ct = np.cos(theta)
    st = np.sin(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)
    tmp1 = R * np.sqrt((qy * cp - qx * sp) ** 2 + (ct * (qx * cp + qy * sp) - qz * st) ** 2)
    tmp2 = 0.5 * L * (qz * ct + (qx * cp + qy * sp) * st)
    val = 2.0 * _jinc(tmp1) * _sinc(tmp2)
    return val * val


@jit(nopython=True, fastmath=True, cache=True, parallel=False)
def assemble_cylinder_A_numba(
    Q: np.ndarray,
    R: float,
    L: float,
    indices: np.ndarray,
    phi: np.ndarray,
    theta: np.ndarray,
    area: np.ndarray,
    bary: np.ndarray,
    n_verts: int,
) -> np.ndarray:
    """Fused cylinder kernel assembly: A[m, v] += sum_q |F|^2 * bary * area."""
    M = Q.shape[0]
    nt = indices.shape[0]
    nq = phi.shape[1]
    A = np.zeros((M, n_verts), dtype=np.float64)
    for t in range(nt):
        i0 = indices[t, 0]
        i1 = indices[t, 1]
        i2 = indices[t, 2]
        for q in range(nq):
            ph = phi[t, q]
            th = theta[t, q]
            ar = area[t, q]
            b0 = bary[t, q, 0] * ar
            b1 = bary[t, q, 1] * ar
            b2 = bary[t, q, 2] * ar
            for m in range(M):
                kval = _ff2(ph, th, Q[m, 0], Q[m, 1], Q[m, 2], R, L)
                A[m, i0] += kval * b0
                A[m, i1] += kval * b1
                A[m, i2] += kval * b2
    return A


@jit(nopython=True, fastmath=True, cache=True)
def assemble_constant_A_numba(
    indices: np.ndarray,
    area: np.ndarray,
    bary: np.ndarray,
    n_verts: int,
) -> np.ndarray:
    """Normalization row Aeq: integrate 1 * basis over sphere."""
    nt = indices.shape[0]
    nq = area.shape[1]
    Aeq = np.zeros(n_verts, dtype=np.float64)
    for t in range(nt):
        i0 = indices[t, 0]
        i1 = indices[t, 1]
        i2 = indices[t, 2]
        for q in range(nq):
            ar = area[t, q]
            Aeq[i0] += bary[t, q, 0] * ar
            Aeq[i1] += bary[t, q, 1] * ar
            Aeq[i2] += bary[t, q, 2] * ar
    return Aeq.reshape(1, n_verts)


# ---------------------------------------------------------------------------
# Generic Python A assembly (moments / custom kernels)
# ---------------------------------------------------------------------------

def _integrate_batch(
    kernel: KernelFn,
    records: list[dict],
    out_nodes: np.ndarray,
    n_verts: int,
) -> np.ndarray:
    out_nodes = np.asarray(out_nodes, dtype=np.float64)
    if out_nodes.ndim == 1:
        out_nodes = out_nodes.reshape(1, -1)
    batch_sz = out_nodes.shape[0]
    A_batch = np.zeros((batch_sz, n_verts), dtype=np.float64)

    for rec in records:
        idx = rec["indices"]
        phi = rec["phi"]
        theta = rec["theta"]
        area = rec["area"]
        bary = rec["bary"]
        nq = len(phi)
        contrib = np.zeros((batch_sz, 3), dtype=np.float64)
        for q in range(nq):
            angles = np.array([[phi[q], theta[q]]], dtype=np.float64)
            kval = np.asarray(kernel(angles, out_nodes), dtype=np.float64).ravel()
            contrib += np.outer(kval, bary[q]) * area[q]
        A_batch[:, idx] += contrib
    return A_batch


def integrate_kernel_sphere(
    kernel: KernelFn,
    simp: np.ndarray,
    in_verts: np.ndarray,
    out_nodes: np.ndarray | float,
    n_sub: int,
    n_jobs: int = -1,
    show_progress: bool = False,
    quad_records: list[dict] | None = None,
    cylinder_RL: tuple[float, float] | None = None,
    constant_kernel: bool = False,
) -> np.ndarray:
    """
    Assemble Fredholm kernel matrix A (M x Nv).

    Fast paths:
      - constant_kernel=True → Numba Aeq assembly
      - cylinder_RL=(R,L) → Numba-fused cylinder |F|^2 assembly
      - otherwise generic Python kernel path (moments etc.)
    """
    in_verts = np.asarray(in_verts, dtype=np.float64)
    n_verts = in_verts.shape[0]

    if np.isscalar(out_nodes) or (isinstance(out_nodes, np.ndarray) and np.asarray(out_nodes).size <= 1):
        out_nodes_arr = np.zeros((1, 3), dtype=np.float64)
        is_scalar_out = True
    else:
        out_nodes_arr = np.asarray(out_nodes, dtype=np.float64)
        if out_nodes_arr.ndim == 1:
            out_nodes_arr = out_nodes_arr.reshape(1, -1)
        is_scalar_out = False

    if quad_records is None:
        if show_progress:
            print(f"Precomputing quadrature (n_sub={n_sub}, n_tri={simp.shape[0]})...")
        quad_records = precompute_triangle_quadrature(in_verts, simp, n_sub)

    # Fast constant path (Aeq)
    if constant_kernel or is_scalar_out:
        indices, phi, theta, area, bary = pack_quad_records(quad_records)
        if show_progress:
            print("Assembling Aeq (Numba)...")
        return assemble_constant_A_numba(indices, area, bary, n_verts)

    # Fast cylinder path
    if cylinder_RL is not None:
        R, L = cylinder_RL
        indices, phi, theta, area, bary = pack_quad_records(quad_records)
        M = out_nodes_arr.shape[0]
        n_workers = 1 if n_jobs == 0 else (n_jobs if n_jobs > 0 else max(1, __import__("os").cpu_count() or 1))
        n_batches = min(n_workers, M) if M > 1 else 1
        if show_progress:
            print(f"Assembling A ({M} x {n_verts}) Numba-fused cylinder, {n_batches} batches...")
        if n_batches == 1:
            return assemble_cylinder_A_numba(
                out_nodes_arr, float(R), float(L), indices, phi, theta, area, bary, n_verts
            )
        edges = np.linspace(0, M, n_batches + 1, dtype=int)

        def _one(b0: int, b1: int) -> np.ndarray:
            return assemble_cylinder_A_numba(
                out_nodes_arr[b0:b1], float(R), float(L), indices, phi, theta, area, bary, n_verts
            )

        parts = Parallel(n_jobs=n_batches)(
            delayed(_one)(int(edges[i]), int(edges[i + 1])) for i in range(n_batches)
        )
        return np.vstack(parts)

    # Generic path
    M = out_nodes_arr.shape[0]
    n_workers = 1 if n_jobs == 0 else (n_jobs if n_jobs > 0 else max(1, __import__("os").cpu_count() or 1))
    n_batches = min(n_workers, M) if M > 1 else 1
    batch_edges = np.linspace(0, M, n_batches + 1, dtype=int)

    def _one(b0: int, b1: int) -> np.ndarray:
        return _integrate_batch(kernel, quad_records, out_nodes_arr[b0:b1], n_verts)

    if n_batches == 1:
        return _one(0, M)
    if show_progress:
        print(f"Assembling A ({M} x {n_verts}) in {n_batches} batches (generic)...")
    parts = Parallel(n_jobs=n_batches)(delayed(_one)(a, b) for a, b in (
        (int(batch_edges[i]), int(batch_edges[i + 1])) for i in range(n_batches)
    ))
    return np.vstack(parts)


# ---------------------------------------------------------------------------
# Gradient regularization matrix B
# ---------------------------------------------------------------------------

def _triangle_gradient_local(V: np.ndarray) -> np.ndarray:
    v1 = V[0] - V[2]
    v2 = V[1] - V[2]
    nv1 = np.linalg.norm(v1)
    v1n = v1 / nv1
    d12 = np.dot(v1n, v2)
    col2_len = np.linalg.norm(v2 - d12 * v1n)
    mat = np.array([[nv1, 0.0], [d12, col2_len]], dtype=np.float64)
    Vinv = np.linalg.inv(mat)
    Y = np.column_stack([Vinv, -Vinv.sum(axis=1)])
    area = spherical_triangle_area(V[0], V[1], V[2])
    return area * (Y.T @ Y)


def integrate_spherical_square_gradient(
    verts: np.ndarray,
    simp: np.ndarray,
    n_jobs: int = -1,
    sparse_out: bool = True,
):
    """
    Build B such that w' B w ≈ ∫ |∇_s f|^2 dΩ.

    Returns scipy sparse CSC by default (exact same operator as dense).
    """
    verts = np.asarray(verts, dtype=np.float64)
    Np = verts.shape[0]

    def _local(t: int) -> tuple[np.ndarray, np.ndarray]:
        idx = simp[t]
        Blocal = _triangle_gradient_local(verts[idx])
        return idx, Blocal

    results = Parallel(n_jobs=n_jobs)(delayed(_local)(t) for t in range(simp.shape[0]))

    rows, cols, data = [], [], []
    for idx, Blocal in results:
        for a in range(3):
            for b in range(3):
                rows.append(idx[a])
                cols.append(idx[b])
                data.append(Blocal[a, b])
    B = sparse.csc_matrix((data, (rows, cols)), shape=(Np, Np), dtype=np.float64)
    B = 0.5 * (B + B.T)
    if sparse_out:
        return B.tocsc()
    return B.toarray()
