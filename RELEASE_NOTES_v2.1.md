# Release v2.1 - DESI DR11 Edge-On Disk Corrugation Pipeline & Calibrated Catalogue

**Accompanying Paper:** H. E. P. Lindstrøm (2027), *"Vertical Disk Corrugations in Edge-On Galaxies with DESI DR11: Resolution-Limited Angular-Diameter-Selected Sample, Calibrated Catalogue, and Morphological and Environmental Controls"*, submitted to *Astronomy & Astrophysics* (manuscript ID: `aa65243-26`, received 30 December 2026).

## Overview
Archives the frozen v2.1 Python reduction, calibration, and statistical analysis pipeline alongside the complete machine-readable catalogue of $N = 764$ edge-on spiral galaxies ($D \le 71.6~\mathrm{Mpc}$, $D_{25} \ge 150~\mathrm{px}$, $i \ge 85^\circ$ for $q_0 = 0.20$) observed in DESI Legacy Imaging Surveys DR11.

## Frozen Classification Summary (`N_clean = 478` / `N_tot = 764`)
- **`Grade_A` ($N = 5$; $1.05\%$ clean-QC, $p_{\mathrm{FP}} = 0.62\%$):** Multi-band/azimuthally confirmed detections (median $A_{z,85} = 0.145~\mathrm{kpc}$, median $\lambda = 4.33~\mathrm{kpc}$).
- **`Grade_B` ($N = 23$; $4.81\%$ clean-QC, $p_{\mathrm{FP}} = 1.00\%$):** Single-band confirmed detections (median $A_{z,85} = 0.063~\mathrm{kpc}$, median $\lambda = 2.13~\mathrm{kpc}$).
- **`Grade_C` ($N = 26$; excluded from clean-QC denominator):** Candidate waves carrying Step 3 quality-control or low-S/N flags.
- **`Null` ($N = 710$ total; $N = 450$ clean-QC):** Sub-threshold ($A_{z,85} < 0.75~\mathrm{px}$), $N_{\mathrm{ext}} < 3$, or global warp-like ($\lambda > L_{\mathrm{meas}}/1.5$) discs.
