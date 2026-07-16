#!/usr/bin/env python3
"""
Forward anisotropic SAS from a known OPDF.

Usage:
  python run_forward_sas.py --opdf output/opdf.npz --shape cylinder \\
      --R 30 --L 500 --volfrac 0.1 --dsld 3.2e-6 --bkgd 1e-4 \\
      --qx-min -0.05 --qx-max 0.05 --nqx 50 --output output/Iq.dat
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from codes.calculations import cylinder_scattering_from_opdf, parallelepiped_scattering_from_opdf


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Forward SAS from OPDF")
    p.add_argument("--opdf", type=Path, required=True, help="NPZ with Y from run_fokker_planck")
    p.add_argument(
        "--shape",
        choices=["cylinder", "parallelepiped"],
        default="cylinder",
        help="Particle form factor",
    )
    p.add_argument("--R", type=float, default=30.0, help="Cylinder radius (Å)")
    p.add_argument("--L", type=float, default=500.0, help="Cylinder length (Å)")
    p.add_argument("--a", type=float, default=20.0, help="Parallelepiped edge a (Å)")
    p.add_argument("--b", type=float, default=40.0, help="Parallelepiped edge b (Å)")
    p.add_argument("--c", type=float, default=200.0, help="Parallelepiped edge c (Å)")
    p.add_argument(
        "--ngamma",
        type=int,
        default=10,
        help="Azimuthal γ samples for parallelepiped orientation average",
    )
    p.add_argument("--volfrac", type=float, default=0.1, help="Particle volume fraction")
    p.add_argument("--dsld", type=float, default=3.2e-6, help="Contrast ΔSLD (Å^-2)")
    p.add_argument("--bkgd", type=float, default=1e-4, help="Background (cm^-1)")
    p.add_argument(
        "--q-file",
        type=Path,
        default=None,
        help="Optional Q points file (Qx Qy [Qz]); overrides the regular grid",
    )
    p.add_argument("--qx-min", type=float, default=-0.05, help="Grid qx min (Å^-1)")
    p.add_argument("--qx-max", type=float, default=0.05, help="Grid qx max (Å^-1)")
    p.add_argument("--qy-min", type=float, default=-0.05, help="Grid qy min (Å^-1)")
    p.add_argument("--qy-max", type=float, default=0.05, help="Grid qy max (Å^-1)")
    p.add_argument("--nqx", type=int, default=50, help="Number of qx samples")
    p.add_argument("--nqy", type=int, default=50, help="Number of qy samples")
    p.add_argument("--output", type=Path, default=Path("output/Iq.dat"), help="Output Qx Qy Qz I")
    return p.parse_args()


def build_q_grid(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if args.q_file is not None:
        raw = np.loadtxt(args.q_file)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        Qx = raw[:, 0]
        Qy = raw[:, 1]
        Qz = raw[:, 2] if raw.shape[1] >= 3 else np.zeros_like(Qx)
        return Qx, Qy, Qz

    qx = np.linspace(args.qx_min, args.qx_max, args.nqx)
    qy = np.linspace(args.qy_min, args.qy_max, args.nqy)
    QX, QY = np.meshgrid(qx, qy, indexing="xy")
    Qx = QX.ravel()
    Qy = QY.ravel()
    Qz = np.zeros_like(Qx)
    return Qx, Qy, Qz


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    opdf = np.load(args.opdf)
    Y = opdf["Y"]
    Qx, Qy, Qz = build_q_grid(args)

    if args.shape == "cylinder":
        I, c = cylinder_scattering_from_opdf(
            Qx, Qy, Qz, Y, args.R, args.L, args.volfrac, args.dsld, args.bkgd
        )
    else:
        I, c = parallelepiped_scattering_from_opdf(
            Qx, Qy, Qz, Y, args.ngamma, args.a, args.b, args.c, args.volfrac, args.dsld, args.bkgd
        )

    out = np.column_stack([Qx, Qy, Qz, I])
    header = f"Qx Qy Qz I ; c={c}"
    np.savetxt(args.output, out, header=header)
    print(f"Wrote {args.output} ({len(I)} points), c={c:.6g}")


if __name__ == "__main__":
    main()
