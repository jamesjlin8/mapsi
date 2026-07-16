"""MAPSI data loading and container."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .calculations import contrast_scale_cylinder, cylinder_form_factor_kernel


KernelFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class MapsiData:
    """Scattering data for MAPSI inversion."""

    Q: np.ndarray  # (M, 3) Angstrom^-1
    I: np.ndarray  # (M,) cm^-1
    sigma: np.ndarray  # (M,) cm^-1
    c: np.ndarray  # (M,) contrast scale
    b: np.ndarray  # (M,) background
    kernel: KernelFn


def load_scattering_txt(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load 5-column SAS text: Qx Qy Qz I sigma.

    Filters rows with sigma == 0 or I <= 0.
    """
    path = Path(path)
    raw = np.loadtxt(path)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.shape[1] < 5:
        raise ValueError(f"Expected >= 5 columns in {path}, got {raw.shape[1]}")
    mask = (raw[:, 4] != 0) & (raw[:, 3] > 0)
    raw = raw[mask]
    Q = raw[:, :3].astype(np.float64)
    I = raw[:, 3].astype(np.float64)
    sigma = raw[:, 4].astype(np.float64)
    return Q, I, sigma


def make_cylinder_data(
    Q: np.ndarray,
    I: np.ndarray,
    sigma: np.ndarray,
    R: float,
    L: float,
    volfrac: float,
    dsld: float,
    bkgd: float,
) -> MapsiData:
    """Build MapsiData for a cylinder kernel with constant c and b."""
    M = len(I)
    c_val = contrast_scale_cylinder(R, L, volfrac, dsld)
    c = np.full(M, c_val, dtype=np.float64)
    b = np.full(M, bkgd, dtype=np.float64)
    kernel = cylinder_form_factor_kernel(R, L)
    return MapsiData(Q=Q, I=I, sigma=sigma, c=c, b=b, kernel=kernel)


def load_cylinder_dataset(
    path: str | Path,
    R: float,
    L: float,
    volfrac: float,
    dsld: float,
    bkgd: float,
) -> MapsiData:
    """Load text file and wrap as cylinder MapsiData."""
    Q, I, sigma = load_scattering_txt(path)
    return make_cylinder_data(Q, I, sigma, R, L, volfrac, dsld, bkgd)
