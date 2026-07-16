"""
Core MAPSI form factors and contrast scaling.

Coordinate convention:
  phi   in [0, 2*pi]  — azimuthal angle
  theta in [0, pi]    — polar angle from +z
  u = (sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta))
"""
from __future__ import annotations

import numpy as np
from numba import jit


# ---------------------------------------------------------------------------
# Bessel / sinc helpers (Numba-compatible)
# ---------------------------------------------------------------------------

@jit(nopython=True, fastmath=True, cache=True)
def numba_j1(x: float) -> float:
    """Bessel J1(x) — Abramowitz & Stegun rational approximation."""
    if x == 0.0:
        return 0.0
    ax = abs(x)
    if ax < 8.0:
        y = x * x
        ans1 = x * (
            72362614232.0
            + y
            * (
                -7895059235.0
                + y
                * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))
            )
        )
        ans2 = (
            144725228442.0
            + y * (2300535178.0 + y * (18583304.74 + y * (89965.84861 + y * (227.1267164 + y * 1.0))))
        )
        return ans1 / ans2
    z = 8.0 / ax
    y = z * z
    xx = ax - 2.356194491
    ans1 = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))))
    ans2 = 0.04687499995 + y * (-0.200249054e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6)))
    ans = np.sqrt(0.636619772 / ax) * (np.cos(xx) * ans1 - z * np.sin(xx) * ans2)
    return ans if x > 0 else -ans


@jit(nopython=True, fastmath=True, cache=True)
def jinc(x: float) -> float:
    """J1(x)/x with lim_{x->0} = 1/2."""
    if abs(x) < 1e-14:
        return 0.5
    return numba_j1(x) / x


@jit(nopython=True, fastmath=True, cache=True)
def mysinc(x: float) -> float:
    """sin(x)/x with lim_{x->0} = 1."""
    if abs(x) < 1e-14:
        return 1.0
    return np.sin(x) / x


# ---------------------------------------------------------------------------
# Contrast / scaling
# ---------------------------------------------------------------------------

def contrast_scale_cylinder(R: float, L: float, volfrac: float, dsld: float) -> float:
    """
    Intensity prefactor c in cm^-1 for cylinders:
        c = 1e8 * pi * R^2 * L * volfrac * dsld^2
    with R, L in Angstrom and dsld in Angstrom^-2.
    """
    return (1.0e8) * np.pi * R**2 * L * volfrac * (dsld**2)


def contrast_scale_parallelepiped(a: float, b: float, c_len: float, volfrac: float, dsld: float) -> float:
    """Intensity prefactor for parallelepipeds: c = 1e8 * a*b*c * volfrac * dsld^2."""
    return (1.0e8) * a * b * c_len * volfrac * (dsld**2)


# ---------------------------------------------------------------------------
# Cylinder form factor |F(q,u)|^2  (MAPSI kernel)
# ---------------------------------------------------------------------------

@jit(nopython=True, fastmath=True, cache=True)
def cylinder_ff_squared_single(
    phi: float, theta: float, qx: float, qy: float, qz: float, R: float, L: float
) -> float:
    """|F|^2 for one (phi, theta) orientation and one q-vector."""
    ct = np.cos(theta)
    st = np.sin(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)
    tmp1 = R * np.sqrt((qy * cp - qx * sp) ** 2 + (ct * (qx * cp + qy * sp) - qz * st) ** 2)
    tmp2 = 0.5 * L * (qz * ct + (qx * cp + qy * sp) * st)
    val = 2.0 * jinc(tmp1) * mysinc(tmp2)
    return val * val


@jit(nopython=True, fastmath=True, cache=True)
def cylinder_ff_squared_batch(
    phi: float, theta: float, Q: np.ndarray, R: float, L: float, out: np.ndarray
) -> None:
    """Fill out[i] = |F(Q[i], u(phi,theta))|^2 for all Q rows."""
    n = Q.shape[0]
    ct = np.cos(theta)
    st = np.sin(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)
    for i in range(n):
        qx = Q[i, 0]
        qy = Q[i, 1]
        qz = Q[i, 2]
        tmp1 = R * np.sqrt((qy * cp - qx * sp) ** 2 + (ct * (qx * cp + qy * sp) - qz * st) ** 2)
        tmp2 = 0.5 * L * (qz * ct + (qx * cp + qy * sp) * st)
        val = 2.0 * jinc(tmp1) * mysinc(tmp2)
        out[i] = val * val


def cylinder_form_factor_kernel(R: float, L: float):
    """
    Return a callable kernel(in_angles, out_Q) for the cylinder form factor.

    in_angles : (K, 2) with columns [phi, theta]
    out_Q     : (M, 3) Q-vectors, or shape ignored for constant kernels
    returns   : (K, M) or (M,) depending on K
    """

    def kernel(in_angles: np.ndarray, out_Q: np.ndarray) -> np.ndarray:
        in_angles = np.atleast_2d(np.asarray(in_angles, dtype=np.float64))
        out_Q = np.asarray(out_Q, dtype=np.float64)
        if out_Q.ndim == 0 or (out_Q.ndim == 1 and out_Q.size <= 1):
            # Constant-kernel path (Aeq): ignore Q
            return np.ones(in_angles.shape[0], dtype=np.float64)
        if out_Q.ndim == 1:
            out_Q = out_Q.reshape(1, -1)
        K = in_angles.shape[0]
        M = out_Q.shape[0]
        result = np.empty((K, M), dtype=np.float64)
        buf = np.empty(M, dtype=np.float64)
        for k in range(K):
            cylinder_ff_squared_batch(in_angles[k, 0], in_angles[k, 1], out_Q, R, L, buf)
            result[k, :] = buf
        if K == 1:
            return result[0, :]
        return result

    return kernel


# ---------------------------------------------------------------------------
# Forward scattering form factors
# ---------------------------------------------------------------------------

@jit(nopython=True, fastmath=True, cache=True)
def cylinder_amplitude(
    qx: float, qy: float, qz: float, R: float, L: float, beta: float, alpha: float
) -> float:
    """Cylinder form-factor amplitude (real); equivalent to 2 * jinc(R*perp) * sinc(L*par/2)."""
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    cb = np.cos(beta)
    sb = np.sin(beta)
    term_perp = np.sqrt((qy * ca - qx * sa) ** 2 + (cb * (qx * ca + qy * sa) - qz * sb) ** 2)
    term_par = qz * cb + (qx * ca + qy * sa) * sb
    return 2.0 * jinc(R * term_perp) * mysinc(0.5 * L * term_par)


@jit(nopython=True, fastmath=True, cache=True)
def cylinder_scattering_from_opdf_kernel(
    Qx: np.ndarray,
    Qy: np.ndarray,
    Qz: np.ndarray,
    Y: np.ndarray,
    R: float,
    L: float,
) -> tuple:
    """
    Integrate |F|^2 over OPDF Y(theta, phi) on a square (theta, phi) grid.
    Returns (P, cumulative_weight) before contrast scaling.
    """
    nangle = Y.shape[0]
    nQ = Qx.shape[0]
    P = np.zeros(nQ, dtype=np.float64)
    cumulative = 0.0
    dangle = np.pi / nangle
    for Jp in range(nangle):
        phi = (Jp + 0.5) * dangle
        for Jt in range(nangle):
            theta = (Jt + 0.5) * dangle
            w = 2.0 * dangle * dangle * np.sin(theta) * Y[Jt, Jp]
            cumulative += w
            for iq in range(nQ):
                amp = cylinder_amplitude(Qx[iq], Qy[iq], Qz[iq], R, L, theta, phi)
                P[iq] += w * amp * amp
    return P, cumulative


def cylinder_scattering_from_opdf(
    Qx: np.ndarray,
    Qy: np.ndarray,
    Qz: np.ndarray,
    Y: np.ndarray,
    R: float,
    L: float,
    volfrac: float,
    dsld: float,
    bkgd: float,
) -> tuple[np.ndarray, float]:
    """Forward I(q) for oriented cylinders. Returns (I, c)."""
    Qx = np.asarray(Qx, dtype=np.float64).ravel()
    Qy = np.asarray(Qy, dtype=np.float64).ravel()
    Qz = np.asarray(Qz, dtype=np.float64).ravel()
    Y = np.asarray(Y, dtype=np.float64)
    P, cum = cylinder_scattering_from_opdf_kernel(Qx, Qy, Qz, Y, R, L)
    c = contrast_scale_cylinder(R, L, volfrac, dsld)
    I = c * P / cum + bkgd
    return I, c


@jit(nopython=True, fastmath=True, cache=True)
def parallelepiped_amplitude(
    qx: float,
    qy: float,
    qz: float,
    a: float,
    b: float,
    c_len: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> float:
    """Parallelepiped form-factor amplitude (real)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    qx_rot = qz * cb + (qx * ca + qy * sa) * sb
    qy_rot = cg * (cb * (qx * ca + qy * sa) - qz * sb) + (qy * ca - qx * sa) * sg
    qz_rot = cg * (qy * ca - qx * sa) - (cb * (qx * ca + qy * sa) - qz * sb) * sg
    return mysinc(0.5 * c_len * qx_rot) * mysinc(0.5 * a * qy_rot) * mysinc(0.5 * b * qz_rot)


@jit(nopython=True, fastmath=True, cache=True)
def parallelepiped_scattering_from_opdf_kernel(
    Qx: np.ndarray,
    Qy: np.ndarray,
    Qz: np.ndarray,
    Y: np.ndarray,
    ngamma: int,
    a: float,
    b: float,
    c_len: float,
) -> tuple:
    """Integrate |F|^2 over OPDF with uniform gamma."""
    nangle = Y.shape[0]
    nQ = Qx.shape[0]
    P = np.zeros(nQ, dtype=np.float64)
    cumulative = 0.0
    dangle = np.pi / nangle
    dgamma = np.pi / ngamma
    for Jg in range(ngamma):
        gamma = (Jg + 0.5) * dgamma
        for Jp in range(nangle):
            phi = (Jp + 0.5) * dangle
            for Jt in range(nangle):
                theta = (Jt + 0.5) * dangle
                w = 2.0 * dangle * dangle * np.sin(theta) * Y[Jt, Jp] / ngamma
                cumulative += w
                for iq in range(nQ):
                    amp = parallelepiped_amplitude(
                        Qx[iq], Qy[iq], Qz[iq], a, b, c_len, phi, theta, gamma
                    )
                    P[iq] += w * amp * amp
    return P, cumulative


def parallelepiped_scattering_from_opdf(
    Qx: np.ndarray,
    Qy: np.ndarray,
    Qz: np.ndarray,
    Y: np.ndarray,
    ngamma: int,
    a: float,
    b: float,
    c_len: float,
    volfrac: float,
    dsld: float,
    bkgd: float,
) -> tuple[np.ndarray, float]:
    """Forward I(q) for oriented parallelepipeds. Returns (I, c)."""
    Qx = np.asarray(Qx, dtype=np.float64).ravel()
    Qy = np.asarray(Qy, dtype=np.float64).ravel()
    Qz = np.asarray(Qz, dtype=np.float64).ravel()
    Y = np.asarray(Y, dtype=np.float64)
    P, cum = parallelepiped_scattering_from_opdf_kernel(Qx, Qy, Qz, Y, ngamma, a, b, c_len)
    c = contrast_scale_parallelepiped(a, b, c_len, volfrac, dsld)
    I = c * P / cum + bkgd
    return I, c


def ones_kernel(in_angles: np.ndarray, out_Q: np.ndarray) -> np.ndarray:
    """Constant kernel for normalization (Aeq)."""
    in_angles = np.atleast_2d(np.asarray(in_angles, dtype=np.float64))
    out_Q = np.asarray(out_Q, dtype=np.float64)
    K = in_angles.shape[0]
    if out_Q.ndim == 0 or (out_Q.ndim == 1 and out_Q.size <= 1):
        return np.ones(K, dtype=np.float64)
    if out_Q.ndim == 1:
        out_Q = out_Q.reshape(1, -1)
    M = out_Q.shape[0]
    if K == 1:
        return np.ones(M, dtype=np.float64)
    return np.ones((K, M), dtype=np.float64)
