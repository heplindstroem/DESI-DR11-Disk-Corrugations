import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE_DIR = r"D:\AstWarp\ExternalGalaxyCorrugation"
SGA_DAT = r"C:\AST2024\SGA\SGA-2020_V03A.dat"
CAT_CSV = os.path.join(BASE_DIR, "data", "CDS_DESI_DR11_Corrugations_N764.csv")
OUT_PDF = os.path.join(BASE_DIR, "tex", "img", "fig_magB_diagnostics.pdf")


def load_mag_leda(dat_path):
    mag_map = {}
    with open(dat_path, "r", encoding="utf-8", errors="replace") as f:
        header = [c.strip() for c in f.readline().strip().split("|")]
        idx = {col: i for i, col in enumerate(header)}
        for line in f:
            parts = line.split("|")
            if len(parts) <= idx["13_MAG_LEDA"]:
                continue
            sid_s = parts[idx["01_SGA_ID"]].strip()
            mag_s = parts[idx["13_MAG_LEDA"]].strip()
            if sid_s.isdigit() and mag_s not in ("", "nan", "NaN", "-99", "-99.0"):
                try:
                    mag_map[int(sid_s)] = float(mag_s)
                except ValueError:
                    pass
    return mag_map


def main():
    mag_map = load_mag_leda(SGA_DAT)
    df = pd.read_csv(CAT_CSV)
    df["Mag_B_LEDA"] = df["01_SGA_ID"].map(mag_map)
    df["Abs_Mag_B"] = df["Mag_B_LEDA"] - 5.0 * np.log10(np.maximum(df["Dist_Mpc"], 0.1)) - 25.0

    valid = df.dropna(subset=["Mag_B_LEDA", "Dist_Mpc"]).copy()
    print(f"Matched 13_MAG_LEDA for {len(valid)} / {len(df)} galaxies.")

    # Print Spearman correlations across confirmed Grade_A + Grade_B waves
    ab = valid[valid["Wave_Grade"].isin(["Grade_A", "Grade_B"])].copy()
    for label, xcol, ycol in [
        ("m_B vs Dist_Mpc (All N=764)", "Dist_Mpc", "Mag_B_LEDA"),
        ("M_B vs Dist_Mpc (All N=764)", "Dist_Mpc", "Abs_Mag_B"),
        ("M_B vs Wave Amplitude A_z (Grade_A+B)", "Abs_Mag_B", "M7_Tractor_Amp_kpc"),
        ("M_B vs Wavelength lambda (Grade_A+B)", "Abs_Mag_B", "M7_Wavelength_kpc"),
    ]:
        sub = valid if "All" in label else ab
        sub = sub.dropna(subset=[xcol, ycol])
        rho, pval = spearmanr(sub[xcol], sub[ycol])
        print(f"  - {label:<42}: rho = {rho:+.3f}, p = {pval:.3e} (N={len(sub)})")

    styles = {
        "Null": ("#B0B8C1", "o", 14, 0.45, "Sub-threshold Null"),
        "Grade_C": ("#E69F00", "^", 24, 0.70, "Grade_C"),
        "Grade_B": ("#0072B2", "s", 28, 0.85, "Grade_B"),
        "Grade_A": ("#D55E00", "*", 110, 0.98, "Grade_A (Gold Standard)"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4))
    fig.subplots_adjust(hspace=0.30, wspace=0.25, top=0.93, bottom=0.08, left=0.08, right=0.97)

    # Panel 1: Apparent m_B vs Dist_Mpc (Malmquist check)
    ax = axes.flat.__getitem__(0)
    for g in ["Null", "Grade_C", "Grade_B", "Grade_A"]:
        s = valid[valid["Wave_Grade"] == g]
        c, m, sz, al, lbl = styles[g]
        ax.scatter(s["Dist_Mpc"], s["Mag_B_LEDA"], c=c, marker=m, s=sz, alpha=al, label=f"{lbl} (N={len(s)})")
    ax.invert_yaxis()
    ax.set_xlabel("Distance D [Mpc]", fontsize=9.5)
    ax.set_ylabel(r"Apparent $B$-Band Magnitude $m_B$ (13_MAG_LEDA)", fontsize=9.5)
    ax.set_title("(a) Apparent Brightness vs. Distance (Malmquist Check)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    # Panel 2: Absolute M_B vs Dist_Mpc
    ax = axes.flat.__getitem__(1)
    for g in ["Null", "Grade_C", "Grade_B", "Grade_A"]:
        s = valid[valid["Wave_Grade"] == g]
        c, m, sz, al, lbl = styles[g]
        ax.scatter(s["Dist_Mpc"], s["Abs_Mag_B"], c=c, marker=m, s=sz, alpha=al)
    ax.invert_yaxis()
    ax.set_xlabel("Distance D [Mpc]", fontsize=9.5)
    ax.set_ylabel(r"Absolute Magnitude $M_B$ [mag]", fontsize=9.5)
    ax.set_title("(b) Intrinsic Luminosity $M_B$ Across Survey Volume", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)

    # Panel 3: Wave Amplitude A_z vs Absolute M_B
    ax = axes.flat.__getitem__(2)
    for g in ["Grade_C", "Grade_B", "Grade_A"]:
        s = valid[valid["Wave_Grade"] == g]
        c, m, sz, al, lbl = styles[g]
        ax.scatter(s["Abs_Mag_B"], s["M7_Tractor_Amp_kpc"], c=c, marker=m, s=sz, alpha=al, label=lbl)
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_xlabel(r"Absolute Magnitude $M_B$ [mag] (Brighter $\rightarrow$)", fontsize=9.5)
    ax.set_ylabel(r"Vertical Wave Amplitude $A_z$ [kpc]", fontsize=9.5)
    ax.set_title("(c) Corrugation Amplitude $A_z$ vs. Host Luminosity $M_B$", fontsize=10, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)

    # Panel 4: Radial Wavelength lambda vs Absolute M_B
    ax = axes.flat.__getitem__(3)
    for g in ["Grade_C", "Grade_B", "Grade_A"]:
        s = valid[valid["Wave_Grade"] == g].dropna(subset=["M7_Wavelength_kpc"])
        c, m, sz, al, lbl = styles[g]
        ax.scatter(s["Abs_Mag_B"], s["M7_Wavelength_kpc"], c=c, marker=m, s=sz, alpha=al)
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_xlabel(r"Absolute Magnitude $M_B$ [mag] (Brighter $\rightarrow$)", fontsize=9.5)
    ax.set_ylabel(r"Radial Wavelength $\lambda$ [kpc]", fontsize=9.5)
    ax.set_title(r"(d) Radial Wavelength $\lambda$ vs. Host Luminosity $M_B$", fontsize=10, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"Saved diagnostic figure -> {OUT_PDF}")


if __name__ == "__main__":
    main()
