import os
import pandas as pd
import numpy as np
from scipy.stats import fisher_exact
import pipeline_config as cfg

old = pd.read_csv(os.path.join(cfg.WORK_DIR, "sga_8methods_results_mc25_backup.csv")).set_index("01_SGA_ID")
new = pd.read_csv(cfg.RESULTS_CSV).set_index("01_SGA_ID")

for sid in (942529, 1214437):
    print(f"SGA-2020 {sid}:")
    print(f"  OLD (N=25) : Grade={old.loc[sid, 'Wave_Grade']} | Az={old.loc[sid, 'M7_Tractor_Amp_kpc']:.4f} +/- {old.loc[sid, 'M7_Amp_Err_kpc']:.4f} | WL={old.loc[sid, 'M7_Wavelength_kpc']} +/- {old.loc[sid, 'M7_WL_Err_kpc']}")
    print(f"  NEW (N=500): Grade={new.loc[sid, 'Wave_Grade']} | Az={new.loc[sid, 'M7_Tractor_Amp_kpc']:.4f} +/- {new.loc[sid, 'M7_Amp_Err_kpc']:.4f} | WL={new.loc[sid, 'M7_Wavelength_kpc']} +/- {new.loc[sid, 'M7_WL_Err_kpc']}")

print("\n--- UPDATED TABLE 1 MEDIANS (N_MC = 500) ---")
for g in ["Grade_A", "Grade_B", "Grade_C", "Null"]:
    sub = new[new["Wave_Grade"] == g]
    comp_frac = 100.0 * (sub["M6_Companions_100kpc"] >= 1).mean()
    print(f"{g:<8}: N={len(sub):3d} ({100*len(sub)/len(new):4.1f}%) | Med Az={sub['M7_Tractor_Amp_kpc'].median():.3f} kpc | Med WL={sub['M7_Wavelength_kpc'].median():.2f} kpc | Med SNRz={sub['Disk_SNR_z'].median():.1f} | Comp={comp_frac:.1f}%")

ab = new[new["Wave_Grade"].isin(["Grade_A", "Grade_B"])]
bpx_buckled = new["BPX_Class"].isin(["Box", "Peanut", "X-shaped"])
n_bpx_wave = (bpx_buckled & new["Wave_Grade"].isin(["Grade_A", "Grade_B"])).sum()
n_bpx_tot = bpx_buckled.sum()
n_unb_wave = ((~bpx_buckled) & new["Wave_Grade"].isin(["Grade_A", "Grade_B"])).sum()
n_unb_tot = (~bpx_buckled).sum()
_, p_bpx = fisher_exact([[n_bpx_wave, n_bpx_tot - n_bpx_wave], [n_unb_wave, n_unb_tot - n_unb_wave]])
print(f"\nBPX Buckled: {n_bpx_wave}/{n_bpx_tot} ({100*n_bpx_wave/n_bpx_tot:.1f}%) vs Unbuckled: {n_unb_wave}/{n_unb_tot} ({100*n_unb_wave/n_unb_tot:.1f}%) | Fisher p = {p_bpx:.4f}")
