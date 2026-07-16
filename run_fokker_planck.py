#!/usr/bin/env python3
"""
Simulate dilute-rod OPDF under linear flow (Fokker–Planck).

By default AR is the Cox effective aspect ratio from cylinder R and L.
Pass --AR only to override.

Usage:
  python run_fokker_planck.py --shear 100 --Dr 17 --R 30 --L 500 \\
      --nangle 20 --output output/opdf.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from codes.fokker_planck import (
    aspect_ratio_factor,
    effective_aspect_ratio_cylinder,
    fokker_planck_dilute_rods,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fokker–Planck OPDF for dilute rods under linear flow"
    )
    p.add_argument(
        "--nangle",
        type=int,
        default=20,
        help="Angular grid size (nangle x nangle on θ,φ ∈ (0,π)); larger = smoother/slower",
    )
    p.add_argument("--shear", type=float, default=100.0, help="Shear rate G used as k12 (1/s)")
    p.add_argument("--Dr", type=float, default=17.0, help="Rotary diffusivity Dr (1/s)")
    p.add_argument(
        "--AR",
        type=float,
        default=None,
        help="Override effective aspect ratio (default: Cox AR from --R/--L)",
    )
    p.add_argument("--R", type=float, default=30.0, help="Cylinder radius (Å); used for Cox AR")
    p.add_argument("--L", type=float, default=500.0, help="Cylinder length (Å); used for Cox AR")
    p.add_argument(
        "--strain",
        type=float,
        default=None,
        help="Total strain γ = G·tstop (default max(100, 0.1·π·AR))",
    )
    p.add_argument("--dt", type=float, default=1000.0, help="Initial timestep guess (adapted)")
    p.add_argument(
        "--store",
        type=int,
        default=10000,
        help="Max integrator steps before giving up",
    )
    p.add_argument("--output", type=Path, default=Path("output/opdf.npz"), help="Output NPZ path")
    p.add_argument("--k11", type=float, default=0.0, help="Velocity-gradient tensor κ11")
    p.add_argument("--k12", type=float, default=None, help="κ12 (default: --shear)")
    p.add_argument("--k13", type=float, default=0.0, help="Velocity-gradient tensor κ13")
    p.add_argument("--k21", type=float, default=0.0, help="Velocity-gradient tensor κ21")
    p.add_argument("--k22", type=float, default=0.0, help="Velocity-gradient tensor κ22")
    p.add_argument("--k23", type=float, default=0.0, help="Velocity-gradient tensor κ23")
    p.add_argument("--k31", type=float, default=0.0, help="Velocity-gradient tensor κ31")
    p.add_argument("--k32", type=float, default=0.0, help="Velocity-gradient tensor κ32")
    p.add_argument("--k33", type=float, default=0.0, help="Velocity-gradient tensor κ33")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.AR is not None:
        AR = float(args.AR)
        ar_source = "override --AR"
    else:
        AR = float(effective_aspect_ratio_cylinder(args.L, args.R))
        ar_source = f"Cox formula from R={args.R}, L={args.L}"

    G = args.shear
    k12 = args.k12 if args.k12 is not None else G
    k = np.array(
        [
            [args.k11, k12, args.k13],
            [args.k21, args.k22, args.k23],
            [args.k31, args.k32, args.k33],
        ],
        dtype=np.float64,
    )
    ARG = aspect_ratio_factor(AR)
    strain = args.strain if args.strain is not None else max(100.0, 0.1 * np.pi * AR)
    tstop = strain / G if G != 0 else strain

    print(f"AR={AR:.6g} ({ar_source}), ARG={ARG:.6g}, strain={strain:.6g}, tstop={tstop:.6g}")

    Y0 = np.ones((args.nangle, args.nangle)) / (4.0 * np.pi)
    result = fokker_planck_dilute_rods(
        args.nangle, k, args.Dr, ARG, Y0, tstart=0.0, store=args.store, tstop=tstop, dt=args.dt
    )

    np.savez_compressed(
        args.output,
        Y=result.Y,
        a2=result.a2,
        a4=result.a4,
        Ytot=result.Ytot,
        phivect=result.phivect,
        thetavect=result.thetavect,
        dt=result.dt,
        steps=result.steps,
        k=k,
        Dr=args.Dr,
        AR=AR,
        ARG=ARG,
        R=args.R,
        L=args.L,
        nangle=args.nangle,
    )
    print(f"Ytot={result.Ytot:.6f}")
    print(f"a2={result.a2}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
