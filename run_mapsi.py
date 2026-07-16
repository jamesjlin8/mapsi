#!/usr/bin/env python3
"""
Run MAPSI inversion on a single 5-column scattering file.

Usage:
  python run_mapsi.py data.txt --R 33 --L 9200 --volfrac 1e-4 --dsld 3.3e-6 \\
      --bkgd 0.007 --N 20 --output output/run1.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from codes.data import load_cylinder_dataset
from codes.mcmc import mapsi_moments_mcmc
from codes.optimize import mapsi
from codes.options import MapsiOptions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAPSI OPDF inversion from 3D SAS")
    p.add_argument(
        "data_file",
        type=Path,
        help="Input text file with columns: Qx Qy Qz I sigma (Å^-1, cm^-1)",
    )
    p.add_argument("--R", type=float, required=True, help="Cylinder radius (Å)")
    p.add_argument("--L", type=float, required=True, help="Cylinder length (Å)")
    p.add_argument("--volfrac", type=float, required=True, help="Particle volume fraction")
    p.add_argument("--dsld", type=float, required=True, help="Contrast ΔSLD (Å^-2)")
    p.add_argument("--bkgd", type=float, required=True, help="Incoherent background (cm^-1)")
    p.add_argument(
        "--N",
        type=int,
        default=20,
        help="Kurihara mesh resolution (vertices grow ~N^2; larger = finer OPDF, slower)",
    )
    p.add_argument(
        "--folds",
        type=int,
        default=20,
        help="Monte Carlo cross-validation folds for choosing λ",
    )
    p.add_argument(
        "--n-sub",
        type=int,
        default=4,
        help="Spherical-triangle quadrature subdivisions when building A and B",
    )
    p.add_argument("--lambda-min", type=float, default=1e-5, help="Smallest ridge λ to try")
    p.add_argument("--lambda-max", type=float, default=1e1, help="Largest ridge λ to try")
    p.add_argument("--n-lambda", type=int, default=20, help="Number of λ values (log-spaced)")
    p.add_argument(
        "--cvsplit",
        type=float,
        default=0.5,
        help="Fraction of Q-points held out per CV fold (0–1)",
    )
    p.add_argument(
        "--moments",
        action="store_true",
        help="After MAP, run MCMC to sample orientation moments 〈u_i u_j〉",
    )
    p.add_argument(
        "--weight-mcmc",
        action="store_true",
        help="After MAP, run MCMC for OPDF weight covariance",
    )
    p.add_argument(
        "--mctrials",
        type=int,
        default=100_000,
        help="MCMC sample count when --moments or --weight-mcmc is set",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs for CV/MCMC (-1 = all CPUs)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("output/mapsi_result.npz"),
        help="Output NPZ (w, verts, simp, λ scores, optional moments)",
    )
    p.add_argument("--seed", type=int, default=None, help="RNG seed for CV/MCMC")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    data = load_cylinder_dataset(
        args.data_file, args.R, args.L, args.volfrac, args.dsld, args.bkgd
    )
    print(f"Loaded {len(data.I)} Q-points from {args.data_file}")

    lambdas = np.logspace(np.log10(args.lambda_min), np.log10(args.lambda_max), args.n_lambda)
    opts = MapsiOptions(
        N=args.N,
        folds=args.folds,
        lambdas=lambdas,
        n_sub=args.n_sub,
        cvsplit=args.cvsplit,
        mctrials=args.mctrials,
        n_jobs=args.n_jobs,
    )
    rng = np.random.default_rng(args.seed)

    result = mapsi(
        data, opts, rng=rng, run_mcmc=args.weight_mcmc, cylinder_RL=(args.R, args.L)
    )

    payload = {
        "w": result.w,
        "wse": result.wse,
        "verts": result.verts,
        "simp": result.simp,
        "lambdas": result.lambdas,
        "scores": result.scores,
        "minlambda": result.minlambda,
        "minlambdase": result.minlambdase,
        "Aeq": result.Aeq,
        "R": args.R,
        "L": args.L,
        "volfrac": args.volfrac,
        "dsld": args.dsld,
        "bkgd": args.bkgd,
        "data_file": str(args.data_file),
    }
    if result.wcovse is not None:
        payload["wcovse"] = result.wcovse

    if args.moments:
        samples, at_mode = mapsi_moments_mcmc(
            result.A,
            result.wse,
            result.minlambdase,
            data,
            opts,
            verts=result.verts,
            simp=result.simp,
            Aeq=result.Aeq,
            B=result.B,
        )
        payload["mom_samples"] = samples
        payload["moments"] = at_mode
        payload["stdmoments"] = samples.std(axis=1)

    np.savez_compressed(args.output, **payload)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
