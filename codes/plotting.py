"""
Visualization for MAPSI OPDF results and scattering patterns.

OPDF plots use matplotlib 3D defaults (plot_surface / Poly3DCollection) with
flow-frame axes: x = u,  y = ∇u,  z = ω.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import RegularGridInterpolator

DEFAULT_CMAP = "turbo"
DEFAULT_SUBDIVIDE = 3
DEFAULT_Y_UPSAMPLE = 8
DEFAULT_IQ_DISPLAY = 0
OPDF_ELEV = 32.0
OPDF_AZIM = 235.0


def subdivide_interpolate(
    verts: np.ndarray,
    simp: np.ndarray,
    n_sub: int,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide a spherical triangle mesh and linearly interpolate weights."""
    verts = np.asarray(verts, dtype=np.float64).copy()
    simp = np.asarray(simp, dtype=np.int64).copy()
    w = np.asarray(w, dtype=np.float64).ravel().copy()
    if n_sub < 1:
        return verts, simp, w

    edge_set: set[tuple[int, int]] = set()
    for v1, v2, v3 in simp:
        for a, b in ((v1, v2), (v2, v3), (v3, v1)):
            edge_set.add((min(int(a), int(b)), max(int(a), int(b))))
    edges = np.asarray(sorted(edge_set), dtype=np.int64)

    for _ in range(n_sub):
        n_verts = verts.shape[0]
        n_edges = edges.shape[0]
        n_simp = simp.shape[0]

        new_verts = np.vstack([verts, np.zeros((n_edges, 3), dtype=np.float64)])
        new_w = np.concatenate([w, np.zeros(n_edges, dtype=np.float64)])
        new_simp = np.zeros((4 * n_simp, 3), dtype=np.int64)
        new_edges: list[tuple[int, int]] = []
        pairmap: dict[tuple[int, int], int] = {}

        for j, (v1, v2) in enumerate(edges):
            mid = 0.5 * (verts[v1] + verts[v2])
            idx = n_verts + j
            new_verts[idx] = mid
            new_w[idx] = 0.5 * (w[v1] + w[v2])
            pairmap[(int(v1), int(v2))] = idx
            new_edges.append((int(v1), idx))
            new_edges.append((idx, int(v2)))

        for k, (v1, v2, v3) in enumerate(simp):
            v1, v2, v3 = int(v1), int(v2), int(v3)
            v12 = pairmap[(min(v1, v2), max(v1, v2))]
            v13 = pairmap[(min(v1, v3), max(v1, v3))]
            v23 = pairmap[(min(v2, v3), max(v2, v3))]
            new_edges.extend([(v12, v13), (v12, v23), (v13, v23)])
            new_simp[4 * k] = [v1, v12, v13]
            new_simp[4 * k + 1] = [v2, v12, v23]
            new_simp[4 * k + 2] = [v3, v13, v23]
            new_simp[4 * k + 3] = [v12, v13, v23]

        verts = new_verts
        w = new_w
        simp = new_simp
        edges = np.asarray(sorted({(min(a, b), max(a, b)) for a, b in new_edges}), dtype=np.int64)

    norms = np.linalg.norm(verts, axis=1, keepdims=True)
    verts = verts / np.maximum(norms, 1e-30)
    return verts, simp, w


def _style_flow_axes(ax) -> None:
    """Standard matplotlib 3D axes for flow-frame OPDF plots."""
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_zlim(-1.0, 1.0)

    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_zticks([-1, 0, 1])

    ax.set_xlabel("u", labelpad=10)
    ax.set_ylabel(r"$\nabla\ u$", labelpad=10)
    ax.set_zlabel(r"$\omega$", labelpad=5)

    ax.view_init(elev=OPDF_ELEV, azim=OPDF_AZIM)
    ax.grid(True)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("0.85")


def _draw_triangle_mesh(
    ax,
    verts: np.ndarray,
    simp: np.ndarray,
    values: np.ndarray,
    cmap: str,
):
    """Solid triangular surface; face color = mean of vertex values."""
    face_vals = values[simp].mean(axis=1)
    vmin = float(face_vals.min())
    vmax = float(face_vals.max())
    if abs(vmax - vmin) < 1e-15:
        vmax = vmin + 1e-15
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)
    rgba = cmap_obj(norm(face_vals))

    coll = Poly3DCollection(
        np.asarray(verts, dtype=np.float64)[simp],
        facecolors=rgba,
        edgecolors="none",
        linewidths=0,
        antialiased=False,
    )
    ax.add_collection3d(coll)
    return norm, cmap_obj


def plot_opdf_sphere(
    verts: np.ndarray,
    simp: np.ndarray,
    w: np.ndarray,
    ax=None,
    cmap: str = DEFAULT_CMAP,
    subdivide: int = DEFAULT_SUBDIVIDE,
):
    """Kurihara-mesh OPDF as a solid spherical surface."""
    if ax is None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    verts_p, simp_p, w_p = subdivide_interpolate(verts, simp, subdivide, w)
    norm, cmap_obj = _draw_triangle_mesh(ax, verts_p, simp_p, w_p, cmap)
    _style_flow_axes(ax)

    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.8)
    cbar.set_label("OPDF weight")
    plt.tight_layout()
    return fig, ax


def _fp_surface_grids(
    Y: np.ndarray, upsample: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build (x, y, z, f) grids for plot_surface from the FP (θ, φ) OPDF.

    Stored Y covers θ,φ ∈ (0, π). The full sphere uses φ ∈ [0, 2π) with
    Y(θ, φ) = Y(θ, φ−π) on the second hemisphere.
    Coordinates: (x,y,z) = (sinθ cosφ, sinθ sinφ, cosθ) → (u, ∇u, ω).
    """
    nangle = Y.shape[0]
    dangle = np.pi / nangle
    theta = (np.arange(nangle) + 0.5) * dangle
    phi = (np.arange(nangle) + 0.5) * dangle

    phi_ext = np.concatenate([[phi[0] - dangle], phi, [phi[-1] + dangle]])
    Y_ext = np.concatenate([Y[:, -1:], Y, Y[:, :1]], axis=1)
    interp = RegularGridInterpolator(
        (theta, phi_ext), Y_ext, bounds_error=False, fill_value=None
    )

    n_t = max(nangle * upsample, nangle)
    n_p = max(2 * nangle * upsample, 2 * nangle)
    theta_f = np.linspace(0.0, np.pi, n_t)
    phi_f = np.linspace(0.0, 2.0 * np.pi, n_p)
    TH, PH = np.meshgrid(theta_f, phi_f, indexing="ij")

    ph_fold = np.mod(PH, np.pi)
    f = interp(np.column_stack([TH.ravel(), ph_fold.ravel()])).reshape(TH.shape)

    x = np.sin(TH) * np.cos(PH)
    y = np.sin(TH) * np.sin(PH)
    z = np.cos(TH)
    return x, y, z, f


def plot_opdf_from_Y(
    Y: np.ndarray,
    ax=None,
    cmap: str = DEFAULT_CMAP,
    upsample: int = DEFAULT_Y_UPSAMPLE,
    subdivide: int = 1,
):
    """
    FP-grid OPDF via matplotlib plot_surface.

    `subdivide` is accepted for API compatibility but unused for the surface path.
    """
    del subdivide
    if ax is None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    x, y, z, f = _fp_surface_grids(Y, upsample=upsample)
    fmin = float(np.nanmin(f))
    fmax = float(np.nanmax(f))
    if abs(fmax - fmin) < 1e-15:
        fmax = fmin + 1e-15
    norm = colors.Normalize(vmin=fmin, vmax=fmax)
    cmap_obj = plt.get_cmap(cmap)
    facecolors = cmap_obj(norm(f))

    ax.plot_surface(
        x,
        y,
        z,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )
    _style_flow_axes(ax)

    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.8)
    cbar.set_label("Y")
    plt.tight_layout()
    return fig, ax


def plot_cv_scores(lambdas: np.ndarray, scores: np.ndarray, ax=None):
    """Plot MCCV mean ± SE vs lambda."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure
    mean = scores.mean(axis=0)
    se = scores.std(axis=0, ddof=0) / np.sqrt(scores.shape[0])
    ax.errorbar(lambdas, mean, yerr=se, fmt="-o", ms=3, color="C0")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("CV score")
    ax.set_title("Monte Carlo cross-validation")
    ax.grid(True, which="both", alpha=0.3, linewidth=0.5)
    return fig, ax


def plot_pattern(
    Qx: np.ndarray,
    Qy: np.ndarray,
    I: np.ndarray,
    ax=None,
    cmap: str = DEFAULT_CMAP,
    display_n: int = DEFAULT_IQ_DISPLAY,
):
    """2D log-intensity map on the native Q grid (no upsampling by default)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure

    Iplot = np.log10(np.maximum(I, 1e-30))
    qx_u = np.unique(np.round(Qx, decimals=12))
    qy_u = np.unique(np.round(Qy, decimals=12))

    if qx_u.size * qy_u.size == I.size and qx_u.size > 1 and qy_u.size > 1:
        order = np.lexsort((Qx, Qy))
        grid = Iplot[order].reshape(qy_u.size, qx_u.size)

        use_upsample = int(display_n) > max(qx_u.size, qy_u.size)
        if use_upsample:
            n_disp = int(display_n)
            qx_f = np.linspace(qx_u.min(), qx_u.max(), n_disp)
            qy_f = np.linspace(qy_u.min(), qy_u.max(), n_disp)
            interp = RegularGridInterpolator(
                (qy_u, qx_u), grid, method="linear", bounds_error=False, fill_value=None
            )
            QYf, QXf = np.meshgrid(qy_f, qx_f, indexing="ij")
            grid_f = interp(np.column_stack([QYf.ravel(), QXf.ravel()])).reshape(n_disp, n_disp)
            qx_plot, qy_plot, grid_plot = qx_f, qy_f, grid_f
        else:
            qx_plot, qy_plot, grid_plot = qx_u, qy_u, grid

        def edges(c):
            dc = np.diff(c)
            e = np.empty(c.size + 1)
            e[1:-1] = 0.5 * (c[:-1] + c[1:])
            e[0] = c[0] - 0.5 * dc[0]
            e[-1] = c[-1] + 0.5 * dc[-1]
            return e

        pcm = ax.pcolormesh(
            edges(qx_plot), edges(qy_plot), grid_plot, cmap=cmap, shading="flat", rasterized=True
        )
        cbar = fig.colorbar(pcm, ax=ax)
        cbar.set_label(r"$\log(I(q))$", fontsize=14)
    else:
        nQ = max(len(I), 1)
        size = max(4.0 * 150000.0 / nQ, 4.0)
        sc = ax.scatter(Qx, Qy, c=Iplot, s=size, cmap=cmap, marker="s", linewidths=0)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(r"$\log(I(q))$", fontsize=14)

    ax.set_aspect("equal")
    ax.set_xlabel(r"$q_x\ [\mathrm{\AA}^{-1}]$", fontsize=16)
    ax.set_ylabel(r"$q_y\ [\mathrm{\AA}^{-1}]$", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.grid(False)
    return fig, ax
