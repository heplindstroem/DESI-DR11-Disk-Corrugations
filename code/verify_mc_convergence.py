import os
import numpy as np
import pandas as pd
import pipeline_config as cfg

old_csv = os.path.join(cfg.WORK_DIR, "sga_8methods_results_mc25_backup.csv")
new_csv = cfg.RESULTS_CSV

df_old = pd.read_csv(old_csv).sort_values("01_SGA_ID").reset_index(drop=True)
df_new = pd.read_csv(new_csv).sort_values("01_SGA_ID").reset_index(drop=True)

print("==================================================================")
print("   PAPER I — MONTE CARLO CONVERGENCE AUDIT (N_MC = 25 vs. 500)    ")
print("==================================================================")
print("Old Grade Counts (N_MC=25) :", df_old["Wave_Grade"].value_counts().to_dict())
print("New Grade Counts (N_MC=500):", df_new["Wave_Grade"].value_counts().to_dict())

grade_diff = df_old[df_old["Wave_Grade"] != df_new["Wave_Grade"]]
print(f"Galaxies changing Wave_Grade: {len(grade_diff)} / {len(df_new)}")
if not grade_diff.empty:
    for idx in grade_diff.index:
        sid = df_new.loc[idx, "01_SGA_ID"]
        print(f"  - SGA-2020 {sid}: {df_old.loc[idx, 'Wave_Grade']} -> {df_new.loc[idx, 'Wave_Grade']}")

waves = df_new["Wave_Grade"].isin(["Grade_A", "Grade_B", "Grade_C"])
amp_err_diff = np.abs(df_new.loc[waves, "M7_Amp_Err_kpc"] - df_old.loc[waves, "M7_Amp_Err_kpc"])
wl_err_diff = np.abs(df_new.loc[waves, "M7_WL_Err_kpc"] - df_old.loc[waves, "M7_WL_Err_kpc"]).dropna()

print(f"\nAcross N = {waves.sum()} wave candidates (Grade_A/B/C):")
print(f"  - Median |Delta Amp_Err_kpc| : {amp_err_diff.median():.5f} kpc (Max = {amp_err_diff.max():.5f} kpc)")
print(f"  - Median |Delta WL_Err_kpc|  : {wl_err_diff.median():.4f} kpc (Max = {wl_err_diff.max():.4f} kpc)")
