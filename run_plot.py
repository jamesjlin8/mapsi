#!/usr/bin/env python3
"""
CLI for MAPSI OPDF / pattern / CV-score plots.

Usage:
  python run_plot.py --opdf output/opdf.npz --save output/opdf.png
  python run_plot.py --pattern output/Iq.dat --save output/Iq.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from codes.plotting import (
    DEFAULT_CMAP,
    DEFAULT_IQ_DISPLAY,
    DEFAULT_SUBDIVIDE,
    DEFAULT_Y_UPSAMPLE,
    plot_cv_scores,
    plot_opdf_from_Y,
    plot_opdf_sphere,
    plot_pattern,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAPSI plotting")
    p.add_argument("--opdf", type=Path, default=None, help="NPZ with Y (FP) or w/verts/simp (MAPSI)")
    p.add_argument("--pattern", type=Path, default=None, help="Iq.dat with columns Qx Qy [Qz] I")
    p.add_argument("--scores", type=Path, default=None, help="NPZ with lambdas and scores arrays")
    p.add_argument("--cmap", type=str, default=DEFAULT_CMAP, help="Matplotlib colormap name")
    p.add_argument(
        "--subdivide",
        type=int,
        default=DEFAULT_SUBDIVIDE,
        help="Mesh subdivisions for Kurihara OPDF plots (smoother surface)",
    )
    p.add_argument(
        "--upsample",
        type=int,
        default=DEFAULT_Y_UPSAMPLE,
        help="Angular upsample factor for FP OPDF plot_surface",
    )
    p.add_argument(
        "--iq-display",
        type=int,
        default=DEFAULT_IQ_DISPLAY,
        help="I(q) display upsample size; 0 = native Q grid",
    )
    p.add_argument("--dpi", type=int, default=220, help="PNG resolution")
    p.add_argument("--save", type=Path, default=None, help="Output image path")
    p.add_argument("--show", action="store_true", help="Open an interactive window")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fig = None

    if args.opdf is not None:
        z = np.load(args.opdf)
        if "w" in z.files and "verts" in z.files:
            w = z["wse"] if "wse" in z.files else z["w"]
            fig, _ = plot_opdf_sphere(
                z["verts"], z["simp"], w, cmap=args.cmap, subdivide=args.subdivide
            )
        elif "Y" in z.files:
            Y = np.array(z["Y"], dtype=np.float64, copy=True)
            if "Ytot" in z.files and float(z["Ytot"]) > 0:
                Y = Y / float(z["Ytot"])
            fig, _ = plot_opdf_from_Y(Y, cmap=args.cmap, upsample=args.upsample)
        else:
            raise SystemExit("OPDF file needs w+verts+simp or Y")

    if args.scores is not None:
        z = np.load(args.scores)
        fig, _ = plot_cv_scores(z["lambdas"], z["scores"])

    if args.pattern is not None:
        raw = np.loadtxt(args.pattern)
        Qx, Qy, I = raw[:, 0], raw[:, 1], raw[:, -1]
        fig, _ = plot_pattern(Qx, Qy, I, cmap=args.cmap, display_n=args.iq_display)

    if fig is None:
        raise SystemExit("Provide --opdf, --pattern, and/or --scores")

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {args.save}")
    if args.show or args.save is None:
        plt.show()


if __name__ == "__main__":
    main()
