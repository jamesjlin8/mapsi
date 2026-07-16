# MAPSI (Python)

Estimate **orientation probability distribution functions (OPDFs)** from anisotropic
small-angle scattering, and simulate OPDF / I(q) for dilute rods under flow.

Run everything from this directory. Library code lives in the `codes/` package;
you only need the `run_*.py` scripts.

```
mapsi/                     ← cd here
  run_mapsi.py             invert one SAS file → OPDF
  run_mapsi_batch.py       invert a folder of SAS files
  run_fokker_planck.py     simulate OPDF under flow
  run_forward_sas.py       OPDF → I(q)
  run_plot.py              plot OPDF / I(q) / CV scores
  codes/                   library package (imported automatically)
  experimentaldata/        example scattering files
  output/                  results
  requirements.txt
```

## Setup

```bash
conda activate mapsi          # or any env with the deps
cd mapsi
pip install -r requirements.txt
export PYTHONPATH=$PWD        # so `import codes` works
```

Requires: numpy, scipy, matplotlib, tqdm, joblib, osqp, **numba**.

---

## Typical workflows

### 1. Simulate flow OPDF → scattering → plot

```bash
python run_fokker_planck.py --shear 100 --Dr 17 --R 30 --L 500 \
    --nangle 20 --strain 100 --output output/opdf.npz

python run_forward_sas.py --opdf output/opdf.npz --R 30 --L 500 \
    --volfrac 0.1 --dsld 3.2e-6 --bkgd 1e-4 --nqx 50 --nqy 50 \
    --output output/Iq.dat

python run_plot.py --opdf output/opdf.npz --upsample 8 --save output/opdf.png
python run_plot.py --pattern output/Iq.dat --save output/Iq.png
```

### 2. Invert experimental SAS → OPDF

Input file columns: `Qx Qy Qz I sigma` (Å⁻¹, cm⁻¹).

```bash
python run_mapsi.py experimentaldata/patrick_data/0p95mgml0s^-1.txt \
    --R 33 --L 9200 --volfrac 1.0127e-4 --dsld 3.3e-6 --bkgd 0.00689699 \
    --N 20 --moments --output output/exp.npz

python run_plot.py --opdf output/exp.npz --save output/exp_opdf.png
```

### 3. Batch invert a folder

```bash
python run_mapsi_batch.py --input-dir experimentaldata/patrick_data \
    --output-dir output --R 33 --L 9200 --volfrac 1.0127e-4 \
    --dsld 3.3e-6 --bkgd 0.00689699
```

Every `run_*.py` supports `-h` for a full flag list.

---

## Parameter reference

### Shared particle / contrast (used by invert + forward SAS)

| Parameter | Meaning |
|-----------|---------|
| `--R` | Cylinder radius (Å) |
| `--L` | Cylinder length (Å) |
| `--a`, `--b`, `--c` | Parallelepiped edge lengths (Å); forward SAS only |
| `--volfrac` | Particle volume fraction |
| `--dsld` | Scattering-length-density contrast Δρ (Å⁻²) |
| `--bkgd` | Constant background intensity (cm⁻¹) |

Intensity model (schematic): \(I(q) = c\,|F|^2_{\mathrm{avg}} + b\), where \(c\) absorbs volume fraction and contrast.

---

### `run_fokker_planck.py` — OPDF under linear flow

Solves the dilute-rod Fokker–Planck equation on an angular grid and writes `Y(θ,φ)`.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `--nangle` | 20 | Grid size: `nangle×nangle` on θ,φ ∈ (0, π). Larger → smoother, slower |
| `--shear` | 100 | Shear rate \(G\) placed in κ₁₂ (1/s) |
| `--Dr` | 17 | Rotary diffusivity (1/s). Péclet ~ \(G/\mathrm{Dr}\) |
| `--R`, `--L` | 30, 500 | Used to compute Cox effective aspect ratio |
| `--AR` | (none) | Override effective AR; if omitted, Cox formula from R,L |
| `--strain` | auto | Total strain \(γ=G\,t_\mathrm{stop}\); default `max(100, 0.1·π·AR)` |
| `--dt` | 1000 | Initial timestep guess (adapted internally) |
| `--store` | 10000 | Max integrator steps |
| `--k11`…`--k33` | mostly 0 | Full velocity-gradient tensor κ; `--k12` defaults to `--shear` |
| `--output` | `output/opdf.npz` | NPZ with `Y`, moments `a2`/`a4`, `AR`, etc. |

**Cox AR** (when `--AR` is omitted): with \(r=L/(2R)\),

\[
\mathrm{AR}_\mathrm{eff}=r\sqrt{\frac{8\pi}{16.35\ln r}}\approx\frac{1.24\,r}{\sqrt{\ln r}}
\]

Then Jeffery factor \(\mathrm{ARG}=(\mathrm{AR}^2-1)/(\mathrm{AR}^2+1)\).

---

### `run_forward_sas.py` — OPDF → I(q)

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `--opdf` | required | NPZ from `run_fokker_planck` (needs `Y`) |
| `--shape` | `cylinder` | `cylinder` or `parallelepiped` |
| `--R`, `--L` | 30, 500 | Cylinder size (Å) |
| `--a`, `--b`, `--c` | 20, 40, 200 | Parallelepiped sizes (Å) |
| `--ngamma` | 10 | γ samples for parallelepiped azimuthal average |
| `--volfrac`, `--dsld`, `--bkgd` | see above | Contrast scaling |
| `--q-file` | none | Optional Q list (`Qx Qy [Qz]`); overrides grid |
| `--qx-min/max`, `--qy-min/max` | ±0.05 | Regular Q grid bounds (Å⁻¹) |
| `--nqx`, `--nqy` | 50 | Grid density |
| `--output` | `output/Iq.dat` | Columns `Qx Qy Qz I` |

Default Qz = 0 (detector plane). Pass `--q-file` for measured 3D Q.

---

### `run_mapsi.py` — invert one SAS file → OPDF

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `data_file` | required | Text: `Qx Qy Qz I sigma` |
| `--R`, `--L`, `--volfrac`, `--dsld`, `--bkgd` | required | Particle / contrast |
| `--N` | 20 | Kurihara mesh resolution (~ more vertices, finer OPDF) |
| `--folds` | 20 | Monte Carlo CV folds to pick ridge λ |
| `--n-sub` | 4 | Spherical-triangle quadrature depth for matrices A, B |
| `--lambda-min/max` | 1e-5 … 10 | Ridge-λ search range |
| `--n-lambda` | 20 | Number of log-spaced λ values |
| `--cvsplit` | 0.5 | Fraction of Q-points held out per CV fold |
| `--moments` | off | MCMC sample orientation moments 〈uᵢuⱼ〉 |
| `--weight-mcmc` | off | MCMC for OPDF weight covariance |
| `--mctrials` | 1e5 | MCMC draws when moments/weight-mcmc on |
| `--n-jobs` | -1 | Parallel jobs (`-1` = all CPUs) |
| `--seed` | none | RNG seed |
| `--output` | `output/mapsi_result.npz` | Weights `w`/`wse`, mesh `verts`/`simp`, CV scores, optional moments |

---

### `run_mapsi_batch.py` — invert a folder

Same physics flags as `run_mapsi.py`, plus:

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `--input-dir` | required | Directory of scattering files |
| `--output-dir` | `output` | One `{stem}.npz` per input file |
| `--pattern` | `*.txt` | Glob inside `--input-dir` |

Defaults for R/L/volfrac/dsld/bkgd match the Patrick cylinder example dataset.

---

### `run_plot.py` — visualization

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `--opdf` | none | NPZ with FP `Y` or MAPSI `w`+`verts`+`simp` |
| `--pattern` | none | `Iq.dat` (`Qx Qy [Qz] I`) |
| `--scores` | none | NPZ with `lambdas`, `scores` (CV curve) |
| `--cmap` | `turbo` | Colormap |
| `--upsample` | 8 | FP OPDF angular upsample for `plot_surface` |
| `--subdivide` | 3 | Extra mesh smoothing for Kurihara OPDF |
| `--iq-display` | 0 | I(q) display upsample; `0` = native grid |
| `--dpi` | 220 | PNG resolution |
| `--save` | none | Output image path |
| `--show` | off | Interactive window (also opens if `--save` omitted) |

OPDF axes: **x = u**, **y = ∇u**, **z = ω**, view `(elev=32, azim=235)`.

---

## Output files

| File | Contents |
|------|----------|
| `opdf.npz` (FP) | `Y`, `Ytot`, `a2`, `a4`, `AR`, `ARG`, angles, … |
| `*.npz` (MAPSI) | `w`, `wse`, `verts`, `simp`, `lambdas`, `scores`, optional `moments` |
| `Iq.dat` | `Qx Qy Qz I` |
| `*.png` | plots from `run_plot.py` |
