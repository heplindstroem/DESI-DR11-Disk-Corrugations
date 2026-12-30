import os
import pandas as pd
import pipeline_config as cfg

cds_df = pd.read_csv(cfg.CDS_CATALOG_CSV)
expected_cols = [
    "01_SGA_ID", "02_SGA_GALAXY", "03_GALAXY", "24_RA", "25_DEC",
    "Dist_Mpc", "Dist_Source", "09_D25_LEDA", "28_PA", "PA_FourierLaguerre",
    "BPX_Class", "Disk_SNR_z", "Step3_QC_Flag", "M6_Companions_100kpc",
    "M6_Closest_Sep_kpc", "in_EGIPS", "Wave_Grade", "M7_Tractor_Amp_px",
    "M7_Amp_Err_px", "M7_Tractor_Amp_kpc", "M7_Amp_Err_kpc", "Az_UpperLim_kpc",
    "M7_Coherent_Crests", "M7_Wavelength_kpc", "M7_WL_Err_kpc", "M7_Wave_SNR",
    "M8_Tractor_gz_Tension"
]
assert list(cds_df.columns) == expected_cols, f"Column mismatch: {list(cds_df.columns)}"

readme_text = """# CDS / VizieR Machine-Readable Catalog Documentation (`README_CDS.md`)

**Title:** Vertical Disk Corrugations in Edge-On Galaxies with DESI DR11: Resolution-Limited Census, $3\\sigma_{\\mathrm{MAD}}$ Catalog, and Environmental Drivers  
**Author:** Hans E. P. Lindstr{\\o}m  
**Journal:** *Astronomy & Astrophysics* (2026)  
**Catalog File:** `CDS_DESI_DR11_Corrugations_N764.csv` (Comma-Separated Values, UTF-8, `764` data rows + `1` header row, `27` columns)

---

## Byte-by-Byte / Column-by-Column Description of `CDS_DESI_DR11_Corrugations_N764.csv`

*Missing / undefined numeric values (e.g., `M6_Closest_Sep_kpc` when `M6_Companions_100kpc = 0`, or `M7_Wavelength_kpc` / `M7_WL_Err_kpc` when `M7_Coherent_Crests < 3` on sub-threshold `Null` disks) are represented by empty strings (`""` / `NaN`) in CSV format.*

| Col | Format | Units | Label | Explanations |
|---:|:---|:---|:---|:---|
| 1 | `I7` | --- | `01_SGA_ID` | Unique integer galaxy identifier from the Siena Galaxy Atlas 2020 (SGA-2020; Moustakas et al. 2023) |
| 2 | `A16` | --- | `02_SGA_GALAXY` | Standard SGA-2020 designation (`SGA-2020 <ID>`) |
| 3 | `A26` | --- | `03_GALAXY` | Primary common or survey galaxy name (NGC, IC, UGC, ESO, PGC, or SDSS designation) from SGA-2020 / HyperLEDA |
| 4 | `F14.10` | `deg` | `24_RA` | Right Ascension (J2000, ICRS) from SGA-2020 |
| 5 | `F14.10` | `deg` | `25_DEC` | Declination (J2000, ICRS) from SGA-2020 |
| 6 | `F6.3` | `Mpc` | `Dist_Mpc` | Adopted luminosity/metric distance ($D \\le 71.600~\\mathrm{Mpc}$ horizon) |
| 7 | `A9` | --- | `Dist_Source` | Distance calibration source: `CF4` (Cosmicflows-4 redshift-independent distance modulus; Tully et al. 2023) or `LEDA_Flow` (HyperLEDA Virgo-infall flow distance adopting $H_0 = 74.6~\\mathrm{km\\,s^{-1}\\,Mpc^{-1}}$; Makarov et al. 2014) |
| 8 | `F9.6` | `arcmin` | `09_D25_LEDA` | Isophotal major-axis diameter $D_{25}$ at $\\mu_B = 25~\\mathrm{mag\\,arcsec^{-2}}$ from HyperLEDA / SGA-2020 |
| 9 | `F9.5` | `deg` | `28_PA` | Catalog major-axis position angle (East of North) from SGA-2020 DR9 |
| 10 | `F7.3` | `deg` | `PA_FourierLaguerre` | Refined major-axis position angle (East of North) measured on DESI DR11 $z$-band via 2D $m=2$ Fourier--Laguerre projection (subject to $\\vert\\Delta\\mathrm{PA}\\vert \\le 3.5^\\circ$ sanity bound) |
| 11 | `A8` | --- | `BPX_Class` | Inner bulge morphology ($0.12 \\le R/R_{25} \\le 0.36$): `Box`, `Peanut`, `X-shaped`, or `Other` (unbuckled) |
| 12 | `F6.2` | --- | `Disk_SNR_z` | Median per-pixel signal-to-noise ratio across the outer stellar disk ($0.36 \\le R/R_{25} \\le 0.80$) in DESI DR11 $z$-band |
| 13 | `A34` | --- | `Step3_QC_Flag` | Automated Stage 3 image quality-control flag (`OK` or warning codes: `LOW_SNR`, `STAR_ON_DISK`, `PA_FALLBACK`, `EDGE_CLIP`, `LARGE_SHIFT`) |
| 14 | `I2` | --- | `M6_Companions_100kpc` | Method 6 count of bound 3D spectroscopic neighbors within $R_{\\mathrm{proj}} \\le 100~\\mathrm{kpc}$ and $\\vert\\Delta v\\vert \\le 500~\\mathrm{km\\,s^{-1}}$ in SGA-2020 |
| 15 | `F6.2` | `kpc` | `M6_Closest_Sep_kpc` | Projected physical separation to the nearest bound 3D companion (blank if `M6_Companions_100kpc = 0`) |
| 16 | `A5` | --- | `in_EGIPS` | Informational cross-match flag (`True`/`False`) indicating membership in the Pan-STARRS EGIPS catalog (Makarov et al. 2022) |
| 17 | `A7` | --- | `Wave_Grade` | Final corrugation detection tier: `Grade_A` ($N=10$, multi-band/azimuthally confirmed multi-method), `Grade_B` ($N=100$, clean-QC single-band confirmed), `Grade_C` ($N=99$, quality-flagged candidate), or `Null` ($N=555$, sub-threshold disk) |
| 18 | `F6.4` | `pix` | `M7_Tractor_Amp_px` | Method 7 vertical midplane wave amplitude $A_z$ in native DESI pixels ($0.262\\arcsec\\,\\mathrm{px}^{-1}$) evaluated on the PSF-scale trace at validated extrema |
| 19 | `F6.4` | `pix` | `M7_Amp_Err_px` | Photometric $1\\sigma$ uncertainty on $A_z$ in pixels derived via $500$ inverse-variance (`Z_IVAR`) Monte Carlo realizations ($1.4826 \\times \\mathrm{MAD}$) |
| 20 | `F6.4` | `kpc` | `M7_Tractor_Amp_kpc` | Physical vertical midplane wave amplitude $A_z$ in kiloparsecs |
| 21 | `F6.4` | `kpc` | `M7_Amp_Err_kpc` | Total $1\\sigma$ uncertainty on physical wave amplitude $A_z$, combining photometric Monte Carlo error and fractional distance uncertainty in quadrature |
| 22 | `F6.4` | `kpc` | `Az_UpperLim_kpc` | Physical vertical wave amplitude $A_z$ for detections (`Grade_A/B/C`) or $3\\sigma_{\\mathrm{MAD}}$ ($0.7902~\\mathrm{px}$) physical upper limit for sub-threshold `Null` disks |
| 23 | `I2` | --- | `M7_Coherent_Crests` | Number of validated alternating positive/negative vertical wave extrema ($N_{\\mathrm{crests}}$) across the outer disk ($N_{\\mathrm{crests}} \\ge 3$ required for wave detection) |
| 24 | `F6.3` | `kpc` | `M7_Wavelength_kpc` | Dominant full radial corrugation wavelength $\\lambda = 2\\,\\langle\\Delta R_{\\mathrm{ext}}\\rangle$ in kiloparsecs (blank if `M7_Coherent_Crests < 3`) |
| 25 | `F6.3` | `kpc` | `M7_WL_Err_kpc` | Total $1\\sigma$ uncertainty on radial wavelength $\\lambda$, combining $500$-realization Monte Carlo peak-localization scatter and distance uncertainty in quadrature |
| 26 | `F5.2` | --- | `M7_Wave_SNR` | Wave detection signal-to-noise ratio relative to the non-parametric $\\sigma_{\\mathrm{MAD}} = 0.2049~\\mathrm{px}$ zero-point dispersion |
| 27 | `F6.4` | `pix` | `M8_Tractor_gz_Tension` | Method 8 multi-band ($g - z$) *Tractor* vertical geometric tension metric ($3\\sigma_{\\mathrm{MAD}} = 0.0873~\\mathrm{px}$) |

---

## Summary Statistics of Frozen Catalog (`N = 764`)

- **`Grade_A`:** `10` galaxies (`1.3%`) — Median $A_z = 0.126~\\mathrm{kpc}$, Median $\\lambda = 3.67~\\mathrm{kpc}$, Median $\\mathrm{SNR}_z = 69.7$
- **`Grade_B`:** `100` galaxies (`13.1%`) — Median $A_z = 0.077~\\mathrm{kpc}$, Median $\\lambda = 6.59~\\mathrm{kpc}$, Median $\\mathrm{SNR}_z = 31.8$
- **`Grade_C`:** `99` galaxies (`13.0%`) — Median $A_z = 0.073~\\mathrm{kpc}$, Median $\\lambda = 3.85~\\mathrm{kpc}$, Median $\\mathrm{SNR}_z = 11.6$
- **`Null`:** `555` galaxies (`72.6%`) — Median $A_z = 0.007~\\mathrm{kpc}$, Median $\\mathrm{SNR}_z = 23.0$
"""

out_targets = [
    os.path.join(cfg.BASE_DIR, "..", "docs", "README_CDS.md"),
    os.path.join(cfg.BASE_DIR, "..", "github", "catalog", "README_CDS.md"),
]
for path in out_targets:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(readme_text)
    print(f"[OK] Wrote verified 27-column CDS ReadMe -> {os.path.abspath(path)}")
