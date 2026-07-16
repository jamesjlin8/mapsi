#!/usr/bin/env python3
"""
Batch MAPSI inversion over a directory of 5-column scattering files.

Usage:
  python run_mapsi_batch.py --input-dir experimentaldata/patrick_data --output-dir output \\
      --R 33 --L 9200 --volfrac 1.0127e-4 --dsld 3.3e-6 --bkgd 0.00689699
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
    p = argparse.ArgumentParser(description="Batch MAPSI inversion")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory of scattering .txt files")
    p.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for *.npz results")
    p.add_argument("--pattern", type=str, default="*.txt", help="Glob for input files inside --input-dir")
    p.add_argument("--R", type=float, default=33.0, help="Cylinder radius (Å)")
    p.add_argument("--L", type=float, default=9200.0, help="Cylinder length (Å)")
    p.add_argument("--volfrac", type=float, default=1.0127e-4, help="Particle volume fraction")
    p.add_argument("--dsld", type=float, default=3.3e-6, help="Contrast ΔSLD (Å^-2)")
    p.add_argument("--bkgd", type=float, default=0.00689699, help="Background (cm^-1)")
    p.add_argument("--N", type=int, default=20, help="Kurihara mesh resolution")
    p.add_argument("--folds", type=int, default=20, help="MCCV folds for λ selection")
    p.add_argument("--n-sub", type=int, default=4, help="Quadrature subdivisions for A/B")
    p.add_argument("--lambda-min", type=float, default=1e-5, help="Smallest ridge λ")
    p.add_argument("--lambda-max", type=float, default=1e1, help="Largest ridge λ")
    p.add_argument("--n-lambda", type=int, default=20, help="Number of λ values")
    p.add_argument("--moments", action="store_true", help="Also sample orientation moments")
    p.add_argument("--mctrials", type=int, default=100_000, help="MCMC samples if --moments")
    p.add_argument("--n-jobs", type=int, default=-1, help="Parallel jobs (-1 = all CPUs)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.input_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files matching {args.pattern} in {args.input_dir}")

    lambdas = np.logspace(np.log10(args.lambda_min), np.log10(args.lambda_max), args.n_lambda)
    opts = MapsiOptions(
        N=args.N,
        folds=args.folds,
        lambdas=lambdas,
        n_sub=args.n_sub,
        mctrials=args.mctrials,
        n_jobs=args.n_jobs,
    )

    for path in files:
        print("=" * 60)
        print(f"Processing {path.name}")
        data = load_cylinder_dataset(
            path, args.R, args.L, args.volfrac, args.dsld, args.bkgd
        )
        result = mapsi(data, opts, cylinder_RL=(args.R, args.L))
        out = args.output_dir / f"{path.stem}.npz"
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
            "data_file": str(path),
        }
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
        np.savez_compressed(out, **payload)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
