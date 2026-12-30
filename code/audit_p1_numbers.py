import os
import pandas as pd
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.stats import fisher_exact
import pipeline_config as cfg


def main():
    cds_path = os.path.join(cfg.WORK_DIR, "CDS_DESI_DR11_Corrugations_N764.csv")
    df = pd.read_csv(cds_path)

    coords = SkyCoord(ra=df["24_RA"].values * u.deg, dec=df["25_DEC"].values * u.deg, frame="icrs")
    b_abs = np.abs(coords.galactic.b.deg)
    df["abs_b"] = b_abs

    dpa = np.abs(df["PA_FourierLaguerre"] - df["28_PA"])
    dpa = np.where(dpa > 90.0, 180.0 - dpa, dpa)
    df["abs_dPA"] = dpa

    print("==================================================================")
    print("   PAPER I — PHASE 1.3 FULL NUMBER AUDIT ON FROZEN N=764 CSV      ")
    print("==================================================================")
    n_cf4 = (df["Dist_Source"] == "CF4").sum()
    n_egips = df["in_EGIPS"].sum()
    print(f"Total N = {len(df)} | CF4 = {n_cf4} ({100.0 * n_cf4 / len(df):.1f}%) | EGIPS = {n_egips} ({100.0 * n_egips / len(df):.1f}%)")
    print(f"Galactic |b|: min={b_abs.min():.1f} deg | >=20 deg: {100.0 * (b_abs >= 20.0).mean():.1f}% | median={np.median(b_abs):.1f} deg")
    print(f"PA_FL |Delta PA| (all N=764): median={np.median(dpa):.2f} deg | mean={np.mean(dpa):.2f} deg | 90th pct={np.percentile(dpa, 90):.2f} deg")

    print("\n--- Grade Breakdown & Medians ---")
    for g in ["Grade_A", "Grade_B", "Grade_C", "Null"]:
        sub = df[df["Wave_Grade"] == g]
        comp_pct = 100.0 * (sub["M6_Companions_100kpc"] >= 1).mean()
        print(
            f"  {g:<8}: N={len(sub):3d} ({100.0 * len(sub) / len(df):4.1f}%) | "
            f"Med Az={sub['M7_Tractor_Amp_kpc'].median():.3f} kpc | "
            f"Med WL={sub['M7_Wavelength_kpc'].median():.2f} kpc | "
            f"Med SNRz={sub['Disk_SNR_z'].median():.1f} | "
            f"Med |b|={sub['abs_b'].median():.1f} deg | "
            f"Comp={comp_pct:.1f}%"
        )

    ab = df[df["Wave_Grade"].isin(["Grade_A", "Grade_B"])]
    iso_ab = ab[ab["M6_Companions_100kpc"] == 0]
    ga_iso = (df[df["Wave_Grade"] == "Grade_A"]["M6_Companions_100kpc"] == 0).sum()
    print(f"\nConfirmed A+B: N={len(ab)} ({100.0 * len(ab) / len(df):.1f}%) | Med WL={ab['M7_Wavelength_kpc'].median():.2f} kpc")
    print(f"Isolated (N_comp=0): {len(iso_ab)}/{len(ab)} ({100.0 * len(iso_ab) / len(ab):.1f}%) | Grade_A isolated: {ga_iso}/10")

    n_macro_ab = (ab["M7_Tractor_Amp_kpc"] >= 0.20).sum()
    n_macro_abc = (df[df["Wave_Grade"].isin(["Grade_A", "Grade_B", "Grade_C"])]["M7_Tractor_Amp_kpc"] >= 0.20).sum()
    print(f"Macro-waves (Az >= 0.20 kpc): clean-QC A/B = {n_macro_ab}/{len(df)} ({100.0 * n_macro_ab / len(df):.2f}%), total A/B/C = {n_macro_abc}")

    # Companion Fisher exact p-values
    n_ga_c = (df[df["Wave_Grade"] == "Grade_A"]["M6_Companions_100kpc"] >= 1).sum()
    n_null_c = (df[df["Wave_Grade"] == "Null"]["M6_Companions_100kpc"] >= 1).sum()
    _, p_ga_c = fisher_exact([[n_ga_c, 10 - n_ga_c], [n_null_c, 555 - n_null_c]])
    n_ab_c = (ab["M6_Companions_100kpc"] >= 1).sum()
    _, p_ab_c = fisher_exact([[n_ab_c, len(ab) - n_ab_c], [n_null_c, 555 - n_null_c]])
    print(f"Companion Fisher p: Grade_A ({n_ga_c}/10) vs Null ({n_null_c}/555) p = {p_ga_c:.3f} | Confirmed A+B ({n_ab_c}/{len(ab)}) vs Null p = {p_ab_c:.3f}")

    # BPX Fisher exact p-value
    bpx = df["BPX_Class"].isin(["Box", "Peanut", "X-shaped"])
    n_bpx_w = (bpx & df["Wave_Grade"].isin(["Grade_A", "Grade_B"])).sum()
    n_unb_w = ((~bpx) & df["Wave_Grade"].isin(["Grade_A", "Grade_B"])).sum()
    _, p_bpx = fisher_exact([[n_bpx_w, bpx.sum() - n_bpx_w], [n_unb_w, (~bpx).sum() - n_unb_w]])
    print(f"BPX Suppression: Buckled={n_bpx_w}/{bpx.sum()} ({100.0 * n_bpx_w / bpx.sum():.1f}%) vs Unbuckled={n_unb_w}/{(~bpx).sum()} ({100.0 * n_unb_w / (~bpx).sum():.1f}%) | Fisher p = {p_bpx:.4f}")


if __name__ == "__main__":
    main()
