"""
Kurihara spherical mesh and spherical-triangle geometry.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull


def spherical_triangle_area(v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> float:
    """Spherical excess area of the unit-sphere triangle with vertices v1,v2,v3."""
    n1 = np.cross(v1, v2)
    n1 = n1 / np.linalg.norm(n1)
    n2 = np.cross(v2, v3)
    n2 = n2 / np.linalg.norm(n2)
    n3 = np.cross(v3, v1)
    n3 = n3 / np.linalg.norm(n3)

    if np.dot(n1, v3) > 0:
        n1 = -n1
        n2 = -n2
        n3 = -n3

    a1 = np.pi - np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0))
    a2 = np.pi - np.arccos(np.clip(np.dot(n2, n3), -1.0, 1.0))
    a3 = np.pi - np.arccos(np.clip(np.dot(n3, n1), -1.0, 1.0))
    return float(a1 + a2 + a3 - np.pi)


def cart_to_sph(x: float, y: float, z: float) -> tuple[float, float]:
    """Convert Cartesian to MAPSI (phi, theta) with theta polar in [0, pi]."""
    phi = np.arctan2(y, x)
    if phi < 0:
        phi += 2.0 * np.pi
    r_xy = np.sqrt(x * x + y * y)
    elevation = np.arctan2(z, r_xy)
    theta = np.pi / 2.0 - elevation
    return float(phi), float(theta)


def sph_to_cart(phi: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    """Spherical (azimuth, elevation) to Cartesian unit vectors → (N, 3)."""
    phi = np.asarray(phi, dtype=np.float64)
    elevation = np.asarray(elevation, dtype=np.float64)
    x = np.cos(elevation) * np.cos(phi)
    y = np.cos(elevation) * np.sin(phi)
    z = np.sin(elevation)
    return np.column_stack([x, y, z])


def kurihara_mesh(N: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Kurihara triangulation of the unit sphere.

    Parameters
    ----------
    N : int
        Equatorial nodes per quadrant (N >= 3). Vertex count ~ 4*(N+1)^2 + 1.

    Returns
    -------
    verts : (Nv, 3) Cartesian vertices
    simp  : (Nt, 3) triangle indices (0-based)
    """
    if N < 3:
        raise ValueError("N must be >= 3")

    phi_list: list[float] = []
    theta_list: list[float] = []

    for i in range(N + 1, -1, -1):
        if i != 0:
            for j in range(1, 4 * i + 1):
                phi_list.append((j - 1) / (4 * i) * 2.0 * np.pi)
                theta_list.append(i / (N + 1) * np.pi / 2.0)
        else:
            phi_list.append(0.0)
            theta_list.append(0.0)

    phi = np.asarray(phi_list, dtype=np.float64)
    theta = np.asarray(theta_list, dtype=np.float64)

    # Polar theta → elevation for sph_to_cart
    elev = np.pi / 2.0 - theta

    # Southern hemisphere: duplicate latitudes below equator (skip equatorial ring)
    n_eq = 4 * (N + 1)
    phi2 = phi[n_eq:]
    elev2 = -elev[n_eq:]

    verts_n = sph_to_cart(phi, elev)
    verts_s = sph_to_cart(phi2, elev2)
    verts = np.vstack([verts_n, verts_s])

    hull = ConvexHull(verts)
    simp = hull.simplices.astype(np.int64)
    return verts, simp


def expected_vertex_count(N: int) -> int:
    """Exact vertex count for the Kurihara mesh construction."""
    # Northern (equator → north pole): sum_{i=1}^{N+1} 4i + 1 = 2(N+1)(N+2)+1
    northern = 2 * (N + 1) * (N + 2) + 1
    # Southern copies everything after the equatorial ring of 4*(N+1) points
    after_eq = northern - 4 * (N + 1)
    return northern + after_eq
