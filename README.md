# Vertical Disk Corrugations in Edge-On Galaxies with DESI DR11

Automated photometric pipeline and machine-readable catalog accompanying **Lindstrøm (2026)** (*Astronomy & Astrophysics*): *"Vertical Disk Corrugations in Edge-On Galaxies with DESI DR11: Resolution-Limited Census, $3\sigma_{\mathrm{MAD}}$ Catalog, and Environmental Drivers"*.

## Overview
This repository implements an end-to-end, fault-tolerant five-stage pipeline analyzing a resolution-limited sample of **$N = 764$ edge-on disk galaxies** ($D \le 71.6~\mathrm{Mpc}$, $D_{25} \ge 150~\mathrm{px}$, $i \ge 85^\circ$) from Data Release 11 (DR11) of the DESI Legacy Imaging Surveys, anchored in the Siena Galaxy Atlas (SGA-2020) and calibrated with Cosmicflows-4 and HyperLEDA distances.

### Pipeline Stages (`code/`)
1. **`code/step1_build_master_sample.py`**: Applies the $A_{z,\min} = 200~\mathrm{pc}$ ($N_{z,\min} = 2.2~\mathrm{px}$) resolution-limited selection function, Cosmicflows-4 / HyperLEDA distance waterfall, and informational EGIPS cross-matching.
2. **`code/step2_download_dr11_cubes.py`**: Retrieves 9-layer multi-extension FITS cutouts ($g, r, z$ coadds, inverse-variance maps, and *Tractor* forward models).
3. **`code/step3_preprocess_cube.py`**: Performs dust-transparent $z$-band nuclear centering, 2D Fourier--Laguerre ($m=2$) position angle refinement, synchronized `NaN` star/companion masking, inner boxy/peanut/X-shaped (BPX) bulge classification, five automated quality-control checks, and Method 6 3D spectroscopic neighbor isolation.
4. **`code/step4_run_all_8_methods.py`**: Evaluates all eight structural metrics (Methods 1--8), two-stage matched-scale vertical wave decomposition ($A_z$, $\lambda$), 500-realization `Z_IVAR` plus distance Monte Carlo uncertainties, and non-parametric $3\sigma_{\mathrm{MAD}}$ candidate grading (`Grade_A`, `Grade_B`, `Grade_C`, `Null`).
5. **`code/step5_generate_diagnostic_pdf.py`**, **`code/generate_paper_tables_and_figures.py`**, **`code/generate_appendix_gradeA_fig.py`**, & **`code/plot_magB_diagnostics.py`**: Renders multi-panel physical-kiloparsec verification PDFs, LaTeX `booktabs` tables, and vector PDF figures.

## Automated Step 3 Quality-Control (`Step3_QC_Flag`) Guards
To prevent instrumental or foreground artifacts from contaminating population statistics (`Grade_A` and `Grade_B`), `step3_preprocess_cube.py` logs five automated quality-control guards (combined with `Disk_SNR_z >= 10.0` in Step 4); any significant oscillation (`>= 3*sigma_MAD`, `N_crests >= 3`) carrying a warning flag is preserved in `Grade_C`:

| Flag (`Step3_QC_Flag`) | Trigger Condition | Physical / Instrumental Purpose |
| :--- | :--- | :--- |
| **`OK`** | All 5 checks pass (`+ Disk_SNR_z >= 10.0` in Step 4) | Eligible for gold-standard `Grade_A` or confirmed `Grade_B` classification. |
| **`LOW_SNR`** | `Disk_SNR_z < 5.0` | Isolates low-surface-brightness or sky-noise-dominated $z$-band cutouts. |
| **`STAR_ON_DISK`** | `Spine_Masked_Frac > 0.25` | Flags targets where bright foreground stars mask >25% of the inner disk spine. |
| **`PA_FALLBACK`** | `|PA_FL - PA_SGA| > 3.5 deg` | Clamps 2D Fourier--Laguerre quadrupole outliers and reverts to SGA `28_PA`. |
| **`EDGE_CLIP`** | `0.85 * R25 > (nx/2 - 5)` | Flags giant nearby disks extending beyond the `1024 x 1024 px` cutout frame. |
| **`LARGE_SHIFT`** | `sqrt(dx^2 + dy^2) > 8.0 px` | Flags targets with large dust-transparent $z$-band nuclear centroid offsets. |

## Machine-Readable Catalog (`catalog/`)
The complete $N = 764$ catalog (`catalog/CDS_DESI_DR11_Corrugations_N764.csv`, 27 columns — full column schema documented in `catalog/README_CDS.md`) includes SGA-2020 identifiers (`01_SGA_ID`, `02_SGA_GALAXY`) alongside common NGC/IC/UGC/PGC names (`03_GALAXY`), astrometric coordinates, calibrated distances (`Dist_Mpc`, `Dist_Source`), 2D Fourier--Laguerre position angles, inner BPX bulge classifications (`BPX_Class`), 3D companion counts (`M6_Companions_100kpc`), eight-method diagnostics, and physical wave amplitudes ($A_z$), radial wavelengths ($\lambda$), coherent crest counts ($N_{\mathrm{crests}}$), and $3\sigma_{\mathrm{MAD}}$ upper limits.

| Wave Grade | $N$ | Fraction | Med. $A_z$ [kpc] | Med. $\lambda$ [kpc] | Med. $\mathrm{SNR}_z$ | Companion Frac. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Grade_A`** | 10 | 1.3% | 0.126 | 3.67 | 69.7 | 30.0% |
| **`Grade_B`** | 100 | 13.1% | 0.077 | 6.59 | 31.8 | 22.0% |
| **`Grade_C`** | 99 | 13.0% | 0.073 | 3.85 | 11.6 | 26.3% |
| **`Null`** | 555 | 72.6% | 0.007 | 3.86 | 23.0 | 17.5% |

## Installation & Quick Start
```bash
pip install -r requirements.txt
cd code
python run_supervisor.py
```

## License & Citation
Released under the MIT License (`LICENSE`). If you use this code or catalog, please cite Lindstrøm (2026, *Astronomy & Astrophysics*).
