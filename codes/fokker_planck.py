"""
Fokker–Planck / Smoluchowski solver for dilute rigid rods on the unit sphere.

Crank–Nicolson finite-volume scheme (Bay 1991 / Férec et al. 2008).

Note: the angular grid uses phi in [0, pi] with a factor of 2 for the
opposite hemisphere (centrosymmetric rods).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized


@dataclass
class FPResult:
    Y: np.ndarray
    a2: np.ndarray
    a4: np.ndarray
    Ytot: float
    phivect: np.ndarray
    thetavect: np.ndarray
    dt: float
    steps: int


def _jeffery_tdot_pdot(k: np.ndarray, r: np.ndarray, t: np.ndarray, p: np.ndarray, ARG: float):
    """Time rates of change of theta and phi basis projections."""
    kr = k @ r
    kTr = k.T @ r
    tdot = (ARG + 1) * 0.5 * np.dot(kr, t) + (ARG - 1) * 0.5 * np.dot(kTr, t)
    pdot = (ARG + 1) * 0.5 * np.dot(kr, p) + (ARG - 1) * 0.5 * np.dot(kTr, p)
    return tdot, pdot


def _flux_contrib(k: np.ndarray, r: np.ndarray, basis: np.ndarray, ARG: float, pre: float) -> float:
    kr = k @ r
    kTr = k.T @ r
    return pre * ((ARG + 1) * 0.25 * np.dot(kr, basis) + (ARG - 1) * 0.25 * np.dot(kTr, basis))


def compute_moments(Y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Integrate Ytot, a2 (6,), a4 (15,) with 2*sin(theta)*dtheta*dphi measure."""
    nangle = Y.shape[0]
    dtheta = np.pi / nangle
    dphi = np.pi / nangle
    Ytot = 0.0
    a2 = np.zeros(6)
    a4 = np.zeros(15)
    for Jp in range(nangle):
        phi = (Jp + 0.5) * dphi
        for Jt in range(nangle):
            theta = (Jt + 0.5) * dtheta
            r = np.array(
                [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
            )
            w = 2.0 * Y[Jt, Jp] * dtheta * dphi * np.sin(theta)
            Ytot += w
            a2[0] += w * r[0] * r[0]
            a2[1] += w * r[0] * r[1]
            a2[2] += w * r[0] * r[2]
            a2[3] += w * r[1] * r[1]
            a2[4] += w * r[1] * r[2]
            a2[5] += w * r[2] * r[2]
            a4[0] += w * r[0] ** 4
            a4[1] += w * r[1] ** 4
            a4[2] += w * r[2] ** 4
            a4[3] += w * r[0] ** 2 * r[1] ** 2
            a4[4] += w * r[0] ** 2 * r[2] ** 2
            a4[5] += w * r[1] ** 2 * r[2] ** 2
            a4[6] += w * r[0] * r[1] ** 3
            a4[7] += w * r[1] * r[2] ** 3
            a4[8] += w * r[0] * r[2] ** 3
            a4[9] += w * r[0] ** 3 * r[1]
            a4[10] += w * r[0] ** 3 * r[2]
            a4[11] += w * r[1] ** 3 * r[2]
            a4[12] += w * r[0] * r[1] * r[2] ** 2
            a4[13] += w * r[0] * r[1] ** 2 * r[2]
            a4[14] += w * r[0] ** 2 * r[1] * r[2]
    return Ytot, a2, a4


def fokker_planck_dilute_rods(
    nangle: int,
    k: np.ndarray,
    Dr: float,
    ARG: float,
    Yinitcond: np.ndarray,
    tstart: float = 0.0,
    store: int = 10000,
    tstop: float = 1.0,
    dt: float = 1000.0,
) -> FPResult:
    """
    Evolve the dilute-rod OPDF under linear flow + rotary diffusion.

    Parameters
    ----------
    nangle : square (theta, phi) grid size
    k : (3,3) velocity gradient
    Dr : rotary diffusivity
    ARG : Jeffery shape factor (AR^2-1)/(AR^2+1)
    Yinitcond : (nangle, nangle) initial OPDF
    """
    k = np.asarray(k, dtype=np.float64)
    nphi = ntheta = nangle
    Cr = 1.0
    alpha = 0.5

    dtheta = np.pi / ntheta
    dphi = np.pi / nphi

    Fe = np.zeros((ntheta, nphi))
    Fw = np.zeros((ntheta, nphi))
    Fn = np.zeros((ntheta, nphi))
    Fs = np.zeros((ntheta, nphi))
    De = np.zeros((ntheta, nphi))
    Dw = np.zeros((ntheta, nphi))
    Dn = np.zeros((ntheta, nphi))
    Ds = np.zeros((ntheta, nphi))
    am = np.zeros((ntheta, nphi))
    ap = np.zeros(ntheta)
    phivect = np.zeros(nphi)
    thetavect = np.zeros(ntheta)

    dt_local = float(dt)

    for Jp in range(nphi):
        JJ = Jp + 0.5
        phi = (Jp + 0.5) * dphi
        phivect[Jp] = phi * 180.0 / np.pi
        for Jt in range(ntheta):
            theta = (Jt + 0.5) * dtheta
            thetavect[Jt] = theta * 180.0 / np.pi
            II = Jt + 0.5

            r = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
            tvec = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
            pvec = np.array([-np.sin(phi), np.cos(phi), 0.0])

            tdot, pdot = _jeffery_tdot_pdot(k, r, tvec, pvec, ARG)
            if tdot < dtheta / dt_local:
                tdot = dtheta / dt_local
            if abs(pdot) < dphi / dt_local:
                pdot = dphi / dt_local
            dt_local = min(abs(Cr * dtheta / tdot), abs(Cr * dphi / pdot), dt_local)

            # East flux (theta + 0.5)
            th_e = (II + 0.5) * dtheta
            r = np.array([np.sin(th_e) * np.cos(phi), np.sin(th_e) * np.sin(phi), np.cos(th_e)])
            tvec = np.array([np.cos(th_e) * np.cos(phi), np.cos(th_e) * np.sin(phi), -np.sin(th_e)])
            Fe[Jt, Jp] = -_flux_contrib(k, r, tvec, ARG, np.sin(th_e) * dphi)
            De[Jt, Jp] = Dr * dphi * np.sin(th_e) / dtheta
            if Jt == ntheta - 1:
                Fe[Jt, Jp] = 0.0
                De[Jt, Jp] = 0.0

            # West flux (theta - 0.5)
            th_w = (II - 0.5) * dtheta
            r = np.array([np.sin(th_w) * np.cos(phi), np.sin(th_w) * np.sin(phi), np.cos(th_w)])
            tvec = np.array([np.cos(th_w) * np.cos(phi), np.cos(th_w) * np.sin(phi), -np.sin(th_w)])
            Fw[Jt, Jp] = _flux_contrib(k, r, tvec, ARG, np.sin(th_w) * dphi)
            Dw[Jt, Jp] = Dr * dphi * np.sin(th_w) / dtheta
            if Jt == 0:
                Fw[Jt, Jp] = 0.0
                Dw[Jt, Jp] = 0.0

            # North flux (phi + 0.5)
            ph_n = (JJ + 0.5) * dphi
            r = np.array([np.sin(theta) * np.cos(ph_n), np.sin(theta) * np.sin(ph_n), np.cos(theta)])
            pvec = np.array([-np.sin(ph_n), np.cos(ph_n), 0.0])
            Fn[Jt, Jp] = -_flux_contrib(k, r, pvec, ARG, dtheta)
            Dn[Jt, Jp] = Dr * dtheta / np.sin(theta) / dphi

            # South flux (phi - 0.5)
            ph_s = (JJ - 0.5) * dphi
            r = np.array([np.sin(theta) * np.cos(ph_s), np.sin(theta) * np.sin(ph_s), np.cos(theta)])
            pvec = np.array([-np.sin(ph_s), np.cos(ph_s), 0.0])
            Fs[Jt, Jp] = _flux_contrib(k, r, pvec, ARG, dtheta)
            Ds[Jt, Jp] = Dr * dtheta / np.sin(theta) / dphi

            if Jp == 0:
                ap[Jt] = np.sin(theta) * dtheta * dphi / dt_local

            am[Jt, Jp] = (
                Fs[Jt, Jp] - Ds[Jt, Jp] + Fn[Jt, Jp] - Dn[Jt, Jp] + Fw[Jt, Jp] - Dw[Jt, Jp] + Fe[Jt, Jp] - De[Jt, Jp]
            )

    steps = int(np.ceil(tstop / dt_local))
    print(f"FP timestep dt={dt_local:.6g}, steps≈{steps}")

    Y = np.array(Yinitcond, dtype=np.float64, copy=True)
    ntot = nphi * ntheta

    # Build sparse CN matrix A (constant in time for steady k, Dr)
    # Indexing: idx = Jt + ntheta * Jp  (0-based)
    rows = []
    cols = []
    vals = []

    def add(row, col, val):
        rows.append(row)
        cols.append(col)
        vals.append(val)

    def idx(i, j):
        return i + ntheta * j

    def neighbor_Y_refs():
        """Yield (i, j, east, west, north, south) index tuples for all cells."""
        for j in range(nphi):
            for i in range(ntheta):
                # East (theta+1), West (theta-1), North (phi+1), South (phi-1)
                if i < ntheta - 1:
                    ie = i + 1
                    je = j
                else:
                    ie, je = 0, j  # periodic theta
                if i > 0:
                    iw, jw = i - 1, j
                else:
                    iw, jw = ntheta - 1, j
                if j < nphi - 1:
                    inn, jn = i, j + 1
                else:
                    inn, jn = ntheta - 1 - i, 0  # reflective
                if j > 0:
                    is_, js = i, j - 1
                else:
                    is_, js = ntheta - 1 - i, nphi - 1  # reflective
                yield i, j, (ie, je), (iw, jw), (inn, jn), (is_, js)

    # Assemble CN matrix with reflective phi boundaries
    for j in range(nphi):
        for i in range(ntheta):
            row = idx(i, j)
            add(row, row, ap[i] - alpha * am[i, j])

            # East
            if i == ntheta - 1:
                ie, je = 0, j
            else:
                ie, je = i + 1, j
            add(row, idx(ie, je), -alpha * (Fe[i, j] + De[i, j]))

            # West
            if i == 0:
                iw, jw = ntheta - 1, j
            else:
                iw, jw = i - 1, j
            add(row, idx(iw, jw), -alpha * (Fw[i, j] + Dw[i, j]))

            # North
            if j == nphi - 1:
                inn, jn = ntheta - 1 - i, 0
            else:
                inn, jn = i, j + 1
            add(row, idx(inn, jn), -alpha * (Fn[i, j] + Dn[i, j]))

            # South
            if j == 0:
                is_, js = ntheta - 1 - i, nphi - 1
            else:
                is_, js = i, j - 1
            add(row, idx(is_, js), -alpha * (Fs[i, j] + Ds[i, j]))

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(ntot, ntot))
    solve = factorized(A)

    def build_b(Ycur: np.ndarray) -> np.ndarray:
        bmat = np.zeros((ntheta, nphi))
        for j in range(nphi):
            for i in range(ntheta):
                if i == ntheta - 1:
                    Ye = Ycur[0, j]
                else:
                    Ye = Ycur[i + 1, j]
                if i == 0:
                    Yw = Ycur[ntheta - 1, j]
                else:
                    Yw = Ycur[i - 1, j]
                if j == nphi - 1:
                    Yn = Ycur[ntheta - 1 - i, 0]
                else:
                    Yn = Ycur[i, j + 1]
                if j == 0:
                    Ys = Ycur[ntheta - 1 - i, nphi - 1]
                else:
                    Ys = Ycur[i, j - 1]
                bmat[i, j] = (1 - alpha) * (
                    (Fe[i, j] + De[i, j]) * Ye
                    + (Fw[i, j] + Dw[i, j]) * Yw
                    + (Fn[i, j] + Dn[i, j]) * Yn
                    + (Fs[i, j] + Ds[i, j]) * Ys
                ) + (ap[i] + (1 - alpha) * am[i, j]) * Ycur[i, j]
        # Column-major flatten for CN right-hand side
        return bmat.ravel(order="F")

    Ytot, a2, a4 = compute_moments(Y)
    time = tstart
    count = 0

    while time < tstop:
        count += 1
        time += dt_local
        b = build_b(Y)
        x = solve(b)
        Y = x.reshape((ntheta, nphi), order="F")
        if np.any(Y < 0):
            print(f"Warning: negative OPDF at t={time}, step={count}; try larger nangle")
            break
        if count % store == 0:
            Ytot, a2, a4 = compute_moments(Y)

    Ytot, a2, a4 = compute_moments(Y)
    return FPResult(
        Y=Y,
        a2=a2,
        a4=a4,
        Ytot=Ytot,
        phivect=phivect,
        thetavect=thetavect,
        dt=dt_local,
        steps=count,
    )


def aspect_ratio_factor(AR: float) -> float:
    """Jeffery shape factor ARG = (AR^2 - 1) / (AR^2 + 1)."""
    return (AR**2 - 1.0) / (AR**2 + 1.0)


def effective_aspect_ratio_cylinder(L: float, R: float) -> float:
    """
    Cox (1971) equivalent aspect ratio for a slender cylinder in Jeffery orbits.

    With geometric r = L/(2R),
      AR_eff = r * sqrt(8π / (16.35 * log r))  ≈  1.24 r / sqrt(log r)

    Prefer this over a hardcoded AR whenever R and L are known.
    """
    r = L / (2.0 * R)
    if r <= 1.0:
        raise ValueError(f"Cylinder aspect L/(2R)={r:.4g} must be > 1 for Cox AR")
    return r * np.sqrt(8.0 * np.pi / (16.35 * np.log(r)))
