# Vertical Disk Corrugations in Edge-On Galaxies with DESI DR11

Automated photometric pipeline and machine-readable catalogue accompanying **Lindstrøm (2027)** (*Astronomy & Astrophysics*): *"Vertical Disk Corrugations in Edge-On Galaxies with DESI DR11: Resolution-Limited Angular-Diameter-Selected Sample, Calibrated Catalogue, and Morphological and Environmental Controls"*.

## Sample & Frozen Pipeline Summary
- **Selected Sample:** $N = 764$ edge-on spirals ($D \le 71.6~\mathrm{Mpc}$, $D_{25} \ge 150~\mathrm{px}$, $i \ge 85^\circ$ for $q_0 = 0.20$).
- **Clean-QC Denominator:** $N_{\mathrm{clean}} = 478$ (`Step3_QC_Flag == OK` and `Disk_SNR_z >= 10.0`).
- **Primary Detections (`Grade_A+B`):** $28/478$ ($5.86\%$, Wilson 95% CI: $4.08\%$--$8.34\%$; completeness-corrected prevalence $8.60\%$):
  - `Grade_A` (multi-band/azimuthally confirmed): $5$ ($1.05\%$, med. $A_{z,85} = 0.145~\mathrm{kpc}$, med. $\lambda = 4.33~\mathrm{kpc}$)
  - `Grade_B` (single-band confirmed): $23$ ($4.81\%$, med. $A_{z,85} = 0.063~\mathrm{kpc}$, med. $\lambda = 2.13~\mathrm{kpc}$)
  - `Grade_C` (QC/SNR-flagged candidate waves): $26$ (excluded from clean-QC denominator)
  - `Null` (sub-threshold or $m=1$ warp-like): $710$ ($450$ clean-QC)

## Repository Structure
- `code/step1_build_master_sample.py`, `code/step2_download_dr11_cubes.py`, `code/step3_preprocess_cube.py`: Sample selection, DR11 cutout retrieval, nuclear centering, Fourier--Laguerre alignment, star/BPX masking, and Step 3 QC guards.
- `code/`: Frozen v2.1 extraction (`step4_v21_frozen.py`), 3,800-mock injection-recovery & perturbation suite (`validate_issue1_mc3_mc10.py`), blind visual audit (`generate_blind_visual_audit.py`), selection function (`MC9_sample_selection_function.py`), mechanism tests (`MC12_mechanism_tests.py`), controlled statistics (`run_controlled_statistics.py`), and publication figures/tables.
- `catalog/CDS_DESI_DR11_Corrugations_N764.csv`: Complete $N = 764$ machine-readable catalogue ($112$ columns; schema documented in `catalog/ReadMe`).
