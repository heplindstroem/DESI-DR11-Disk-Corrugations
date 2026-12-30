import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
import pipeline_config as cfg
from step4_v21_frozen import FROZEN_PARAMS, trace_vertical_wave, nan_gaussian

IMG_OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalog"))
os.makedirs(IMG_OUT_DIR, exist_ok=True)
ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

def plot_fig1_selection_truncation(df):
    """Fig. 1 (MC9): Malmquist truncation wedge (MB vs D and Physical D25 vs D)."""
    d = df["Dist_Mpc"].values
    mb = pd.to_numeric(df["13_MAG_LEDA"], errors="coerce") - 5.0 * np.log10(np.maximum(d, 0.1) * 1e5)
    d25_kpc = df["09_D25_LEDA"].values * 60.0 * df["kpc_per_arcsec"].values
    g = df["Wave_Grade"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    plt.subplots_adjust(wspace=0.26, left=0.07, right=0.98, top=0.90, bottom=0.14)

    styles = [
        ("Null", "#b0b5bd", "o", 14, 0.55, "Null (N=710)"),
        ("Grade_C", "#e69f00", "^", 24, 0.80, "Grade_C QC-flagged (N=26)"),
        ("Grade_B", "#0072b2", "s", 28, 0.90, "Grade_B (N=23)"),
        ("Grade_A", "#d55e00", "*", 85, 1.00, "Grade_A (N=5)"),
    ]
    for gr, col, mk, sz, al, lbl in styles:
        m = (g == gr) & np.isfinite(mb)
        ax1.scatter(d[m], mb[m], c=col, marker=mk, s=sz, alpha=al, edgecolors="none", label=lbl)
        ax2.scatter(d[m], d25_kpc[m], c=col, marker=mk, s=sz, alpha=al, edgecolors="none", zorder=(6 if gr=="Grade_A" else 3), label=lbl)

    d_grid = np.linspace(2.0, 71.6, 200)
    d25_floor = 150.0 * 0.262 * (d_grid * 1000.0 / 206264.806)
    ax2.plot(d_grid, d25_floor, color="black", ls="--", lw=1.4, label=r"$D_{25,\min}(D)$ ($150\,$px)")
    ax2.fill_between(d_grid, 0, d25_floor, color="#f2dede", alpha=0.35)
    ax2.axvline(71.6, color="darkred", ls=":", lw=1.2)
    ax1.axvline(71.6, color="darkred", ls=":", lw=1.2, label=r"$D_{\max} = 71.6\,$Mpc")

    ax1.invert_yaxis()
    ax1.set_xlabel("Distance $D$ [Mpc]")
    ax1.set_ylabel("Absolute Magnitude $M_B$ [mag]")
    ax1.set_title("(a) Luminosity–Distance Malmquist Wedge ($N = 764$)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    ax2.set_xlabel("Distance $D$ [Mpc]")
    ax2.set_ylabel("Physical Optical Diameter $D_{25}$ [kpc]")
    ax2.set_ylim(0, 88.0)
    ax2.set_title("(b) Angular-Diameter Floor $D_{25} \\geq 150\\,$px")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.savefig(os.path.join(IMG_OUT_DIR, "fig1_selection_truncation.pdf"))
    plt.close(fig)

def plot_fig2_validation_pa_roc(df, heldout_df, sim_sum):
    """Fig. 2 (MC1 + MC10): PA_FL refinement distribution + 3,800-mock completeness & ROC."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    plt.subplots_adjust(wspace=0.26, left=0.07, right=0.98, top=0.90, bottom=0.15)

    pa_ok = df[~df["PA_Fallback_Flag"].astype(bool)]["PA_Diff_deg"].abs().dropna()
    ax1.hist(pa_ok, bins=28, range=(0, 3.5), color="#2b5c8f", edgecolor="white", alpha=0.88)
    med_pa = float(pa_ok.median())
    ax1.axvline(med_pa, color="#d55e00", ls="--", lw=1.6, label=f"Median $|\\Delta\\mathrm{{PA}}| = {med_pa:.2f}^\\circ$ ($N=610$)")
    ax1.set_xlabel(r"$|\mathrm{PA}_{\mathrm{FL}} - \mathrm{PA}_{\mathrm{SGA}}|$ [deg]")
    ax1.set_ylabel("Galaxy Count")
    ax1.set_title("(a) 2D Fourier–Laguerre PA Refinement")
    ax1.legend(loc="upper right", frameon=True)

    inj = heldout_df[~heldout_df["is_null"]]
    az_bins = [0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]
    c_bpx, c_non = [], []
    for a in az_bins:
        sub_b = inj[inj["is_bpx"] & np.isclose(inj["Az_true_kpc"], a)]
        sub_n = inj[(~inj["is_bpx"]) & np.isclose(inj["Az_true_kpc"], a)]
        c_bpx.append(100.0 * float(sub_b["Detected_AB"].mean()) if len(sub_b) else np.nan)
        c_non.append(100.0 * float(sub_n["Detected_AB"].mean()) if len(sub_n) else np.nan)

    ax2.plot(np.array(az_bins) * 1000.0, c_non, "o-", color="#0072b2", lw=1.8, label="Non-BPX Mocks (Held-Out)")
    ax2.plot(np.array(az_bins) * 1000.0, c_bpx, "s--", color="#d55e00", lw=1.8, label="BPX Bulge Mocks (Held-Out)")
    ax2.axhline(1.62, color="gray", ls=":", lw=1.2, label=r"Null $p_{\mathrm{FP}} = 1.62\%$ ($A+B$)")
    ax2.set_xlabel("Injected Wave Amplitude $A_z$ [pc]")
    ax2.set_ylabel("Recovery Completeness [%]")
    ax2.set_ylim(0, 100)
    ax2.set_title("(b) Held-Out Injection Recovery ($N=2{,}400$)")
    ax2.legend(loc="lower right", frameon=True)

    fig.savefig(os.path.join(IMG_OUT_DIR, "fig2_validation_pa_roc.pdf"))
    plt.close(fig)

def plot_fig3_amp_wl_attenuation(df, sim_sum):
    """Fig. 3 (MC3 + MC4): Calibrated Az distribution + untruncated lambda vs L_meas/1.5 + attenuation f(lambda)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    plt.subplots_adjust(wspace=0.26, left=0.07, right=0.98, top=0.90, bottom=0.15)

    clean = df[(df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)]
    det = clean[clean["Wave_Grade"].isin(["Grade_A", "Grade_B"])]
    nul = clean[clean["Wave_Grade"] == "Null"]

    bins = np.linspace(0, 0.30, 26)
    ax1.hist(nul["M7_Tractor_Amp_kpc"], bins=bins, color="#b0b5bd", alpha=0.75, log=True, label=f"Clean Null (N={len(nul)})")
    ax1.hist(det["M7_Tractor_Amp_kpc"], bins=bins, color="#d55e00", alpha=0.88, log=True, label=f"Grade_A/B (N={len(det)})")
    ax1.axvline(0.20, color="black", ls="--", lw=1.3, label="200 pc Full-Volume Floor")
    ax1.set_xlabel("Vertical Wave Amplitude $A_{z,85}$ [kpc]")
    ax1.set_ylabel("Galaxy Count (log scale)")
    ax1.set_title("(a) Calibrated Amplitude Distribution ($N_{\\mathrm{clean}}=478$)")
    ax1.legend(loc="upper right", frameon=True)

    wl_ok = det[det["M7_Wavelength_kpc"].notna() & (~det["M7_WL_Unconstrained"].astype(bool))]
    wl_unc = det[det["M7_Wavelength_kpc"].notna() & (det["M7_WL_Unconstrained"].astype(bool))]
    ax2.scatter(wl_unc["M7_L_Meas_kpc"], wl_unc["M7_Wavelength_kpc"], facecolors="none", edgecolors="#7f7f7f", s=36, label="Unconstrained $\\lambda$ ($N_{\\mathrm{ext}}=3$)")
    ax2.scatter(wl_ok["M7_L_Meas_kpc"], wl_ok["M7_Wavelength_kpc"], c="#0072b2", s=46, zorder=4, label="Constrained $\\lambda$ ($\\geq 2$ intervals)")
    x_l = np.linspace(2, max(25.0, float(det["M7_L_Meas_kpc"].max()) * 1.05), 100)
    ax2.plot(x_l, x_l / 1.5, color="darkred", ls="--", lw=1.3, label=r"Baseline Ceiling $L_{\mathrm{meas}}/1.5$")
    ax2.set_xlabel("Searched Radial Baseline $L_{\\mathrm{meas}}$ [kpc]")
    ax2.set_ylabel("Radial Wavelength $\\lambda$ [kpc]")
    ax2.set_title("(b) Wavelength vs. Searched Baseline")
    ax2.legend(loc="upper left", frameon=True)

    fig.savefig(os.path.join(IMG_OUT_DIR, "fig3_amplitude_wavelength_dist.pdf"))
    plt.close(fig)
def plot_example_atlas_6col(df, gal_ids, out_pdf, title_prefix=""):
    """MC2 + MC12 + MC14: 6-column publication atlas (Data, Model, Residual, Mask/Ap, z0(x)+extrema, hz(x))."""
    n_rows = len(gal_ids)
    fig, axes = plt.subplots(n_rows, 6, figsize=(16.5, 2.55 * n_rows), dpi=300)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    plt.subplots_adjust(wspace=0.25, hspace=0.36, left=0.045, right=0.99, top=0.93, bottom=0.07)
    for r_idx, sid in enumerate(gal_ids):
        row = df[df["01_SGA_ID"] == int(sid)].iloc[0]
        gal_name = str(row["03_GALAXY"])
        grade = str(row["Wave_Grade"])
        pixscale = float(row.get("Pixscale_Used", 0.262))
        px_to_kpc = pixscale * float(row["kpc_per_arcsec"])
        r25_px = (0.5 * float(row["09_D25_LEDA"]) * 60.0) / pixscale
        r_in, r_out = 0.36 * r25_px, 0.80 * r25_px
        cube_path = os.path.join(ALIGNED_DIR, f"SGA_{int(sid)}_aligned_cube.fits")
        with fits.open(cube_path, memmap=False) as hdul:
            layers = {h.name.strip().upper(): h.data.astype(float) for h in hdul if h.data is not None and h.name}
        z_img, z_mod = layers["Z"], layers["Z_MODEL"]
        _, _, z_sky = sigma_clipped_stats(np.nan_to_num(z_img, nan=0.0), sigma=3.0, maxiters=5)
        z_sky = max(float(z_sky), 1e-5)
        ny, nx = z_img.shape
        my, mx = ny // 2, nx // 2
        half_x = int(min(mx - 2, max(60, round(1.02 * r25_px))))
        half_y = int(min(my - 2, max(24, round(0.32 * r25_px))))
        sl_y = slice(my - half_y, my + half_y + 1)
        sl_x = slice(mx - half_x, mx + half_x + 1)
        d_crop = z_img[sl_y, sl_x]
        m_crop = 0.5 * (d_crop + d_crop[::-1, :])
        res_crop = d_crop - m_crop
        mask_crop = np.isnan(d_crop).astype(float)
        vmax = max(5.0 * z_sky, float(np.nanpercentile(d_crop, 99.0)))
        vmin = -1.0 * z_sky
        rmax = max(24.0 * z_sky, float(np.nanpercentile(np.abs(res_crop), 95.0)))
        ext_kpc = [-half_x * px_to_kpc, half_x * px_to_kpc, -half_y * px_to_kpc, half_y * px_to_kpc]
        r_z, z0_z, amp_px, n_ext, wl_px, _, _, _, _, ext_recs = trace_vertical_wave(
            z_img, z_mod, r_in, r_out, r25_px=r25_px, zh_band=8, sky_std=z_sky,
            return_extrema_records=True, gal_meta={"sga_id": int(sid), "gal_name": gal_name, "pixscale": pixscale, "kpc_arcsec": float(row["kpc_per_arcsec"])}
        )
        ax_row = axes[r_idx]
        ax_row[0].imshow(np.nan_to_num(d_crop, nan=0.0), origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=ext_kpc, aspect="auto")
        ax_row[0].set_ylabel(f"{gal_name}\n({grade})\n$z$ [kpc]", fontsize=8)
        ax_row[1].imshow(np.nan_to_num(m_crop, nan=0.0), origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=ext_kpc, aspect="auto")
        ax_row[2].imshow(np.nan_to_num(res_crop, nan=0.0), origin="lower", cmap="RdBu_r", vmin=-rmax, vmax=rmax, alpha=0.78, extent=ext_kpc, aspect="auto")
        ax_row[3].imshow(np.nan_to_num(d_crop, nan=0.0), origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax, extent=ext_kpc, aspect="auto")
        ax_row[3].imshow(np.ma.masked_where(mask_crop < 0.5, mask_crop), origin="lower", cmap="autumn", alpha=0.65, extent=ext_kpc, aspect="auto")
        for sgn in (-1, 1):
            ax_row[3].axvline(sgn * r_in * px_to_kpc, color="cyan", ls="--", lw=0.9)
            ax_row[3].axvline(sgn * r_out * px_to_kpc, color="lime", ls=":", lw=0.9)
        ax4 = ax_row[4]
        ax4.axhline(0.0, color="black", lw=0.7)
        thr_kpc = 0.75 * px_to_kpc
        ax4.axhline(thr_kpc, color="gray", lw=0.7, ls="--")
        ax4.axhline(-thr_kpc, color="gray", lw=0.7, ls="--")
        ax4.axvspan(-r_in * px_to_kpc, r_in * px_to_kpc, color="lightgray", alpha=0.45)
        if len(r_z) > 0:
            xk, zk = r_z * px_to_kpc, z0_z * px_to_kpc
            ax4.plot(xk[xk < 0], zk[xk < 0], color="#0072b2", lw=1.2)
            ax4.plot(xk[xk > 0], zk[xk > 0], color="#0072b2", lw=1.2)
            for rec in ext_recs:
                if rec["Counted_Flag"]:
                    ax4.scatter([rec["x_kpc"]], [rec["z0_kpc"]], color="#d55e00", s=28, zorder=5)
                    ax4.text(rec["x_kpc"], rec["z0_kpc"], str(rec["Counted_Index"]), fontsize=6.5, fontweight="bold", color="darkred", ha="center", va="bottom")
                else:
                    ax4.scatter([rec["x_kpc"]], [rec["z0_kpc"]], facecolors="none", edgecolors="gray", s=20, zorder=4)
        ax4.set_xlim(-r_out * 1.05 * px_to_kpc, r_out * 1.05 * px_to_kpc)
        yl = max(1.6 * thr_kpc, 1.35 * amp_px * px_to_kpc)
        ax4.set_ylim(-yl, yl)
        ax4.text(0.03, 0.90, f"$A_z={row['M7_Tractor_Amp_kpc']:.3f}\\,$kpc ($N_{{ext}}={int(n_ext)}$)", transform=ax4.transAxes, fontsize=7.2, bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.85, lw=0.4))
        ax5 = ax_row[5]
        zc = np.arange(-8, 9, dtype=float)
        smooth = nan_gaussian(z_img[my - 12:my + 13, :], sigma=1.2)
        sy = smooth.shape[0] // 2
        dxs = np.concatenate([np.arange(-int(round(r_out)), -int(round(r_in)) + 1), np.arange(int(round(r_in)), int(round(r_out)) + 1)])
        hz_d, hz_m, x_h = [], [], []
        for dx in dxs:
            cx = mx + int(dx)
            if 0 <= cx < nx:
                w = np.clip(np.nan_to_num(smooth[sy - 8:sy + 9, cx], nan=0.0) - 1.5 * z_sky, 0.0, None)
                mw = np.clip(np.nan_to_num(z_mod[my - 8:my + 9, cx], nan=0.0) - 1.5 * z_sky, 0.0, None)
                if np.sum(w) > 0 and np.sum(mw) > 0:
                    mu = np.sum(zc * w) / np.sum(w)
                    mmu = np.sum(zc * mw) / np.sum(mw)
                    hz_d.append(np.sqrt(np.sum(((zc - mu) ** 2) * w) / np.sum(w)) * px_to_kpc)
                    hz_m.append(np.sqrt(np.sum(((zc - mmu) ** 2) * mw) / np.sum(mw)) * px_to_kpc)
                    x_h.append(dx * px_to_kpc)
        if len(x_h) > 4:
            xh = np.array(x_h); hd = np.array(hz_d); hm = np.array(hz_m)
            ax5.plot(xh[xh < 0], hd[xh < 0], color="#009e73", lw=1.1, label="Data $h_z(x)$")
            ax5.plot(xh[xh > 0], hd[xh > 0], color="#009e73", lw=1.1)
            ax5.plot(xh[xh < 0], hm[xh < 0], color="black", ls="--", lw=0.9, label="Model $h_z(x)$")
            ax5.plot(xh[xh > 0], hm[xh > 0], color="black", ls="--", lw=0.9)
        ax5.axvspan(-r_in * px_to_kpc, r_in * px_to_kpc, color="lightgray", alpha=0.45)
        ax5.set_xlim(-r_out * 1.05 * px_to_kpc, r_out * 1.05 * px_to_kpc)
        if r_idx == 0:
            col_titles = ["(1) $z$-band Data", "(2) Symmetric Ref.", "(3) Asym. Residual", "(4) Mask & Aperture", "(5) Midplane $z_0(x)$ [kpc]", "(6) Thickness $h_z(x)$ [kpc]"]
            for c_i, ct in enumerate(col_titles):
                ax_row[c_i].set_title(ct, fontsize=8.8, fontweight="bold")
            ax5.legend(loc="upper right", fontsize=6.5, frameon=True)
        if r_idx == n_rows - 1:
            for a in ax_row:
                a.set_xlabel("$x$ [kpc]", fontsize=8)
        for a in ax_row:
            a.tick_params(labelsize=7)
    fig.savefig(out_pdf)
    plt.close(fig)
def plot_fig5_controlled_forest(stats_bundle):
    """Fig. 5 (MC7 + MC8): Controlled Odds-Ratio forest plot replacing unadjusted bar chart."""
    mc8 = stats_bundle["MC8_BPX_controlled_analysis"]
    mc7 = stats_bundle["MC7_companion_controlled_analysis"]
    models = [
        ("BPX: Unadjusted (0.36–0.80 $R_{25}$)", mc8["unadjusted_OR"], 0.15, 1.78, "#d55e00"),
        ("BPX: Adjusted (D, Size, $M_B$, $i$, S/N, Comp)", mc8["logistic_adjusted_no_type"]["adjusted_OR"], mc8["logistic_adjusted_no_type"]["OR_95CI_lo"], mc8["logistic_adjusted_no_type"]["OR_95CI_hi"], "#d55e00"),
        ("BPX: Full Model (+ Hubble Type)", mc8["logistic_adjusted_with_type"]["adjusted_OR"], mc8["logistic_adjusted_with_type"]["OR_95CI_lo"], mc8["logistic_adjusted_with_type"]["OR_95CI_hi"], "#d55e00"),
        ("Companion: Unadjusted Clean-QC", mc7["logistic_unadjusted"]["adjusted_OR"], mc7["logistic_unadjusted"]["OR_95CI_lo"], mc7["logistic_unadjusted"]["OR_95CI_hi"], "#0072b2"),
        ("Companion: Adjusted (D, Size, S/N)", mc7["logistic_dist_size_snr"]["adjusted_OR"], mc7["logistic_dist_size_snr"]["OR_95CI_lo"], mc7["logistic_dist_size_snr"]["OR_95CI_hi"], "#0072b2"),
        ("Companion: Full Model (+ $M_B$, Type, $i$, BPX)", mc7["logistic_full"]["adjusted_OR"], mc7["logistic_full"]["OR_95CI_lo"], mc7["logistic_full"]["OR_95CI_hi"], "#0072b2"),
        ("Companion: Excl. In-Image ($d > 2 R_{25}$)", mc7["logistic_excluding_in_image_companions"]["adjusted_OR"], mc7["logistic_excluding_in_image_companions"]["OR_95CI_lo"], mc7["logistic_excluding_in_image_companions"]["OR_95CI_hi"], "#0072b2"),
    ][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    plt.subplots_adjust(left=0.45, right=0.97, top=0.90, bottom=0.16)
    ax.axvline(1.0, color="black", ls="--", lw=1.1, label="Null Effect (OR = 1.0)")
    for idx, (lbl, or_v, lo, hi, col) in enumerate(models):
        ax.errorbar(or_v, idx, xerr=[[or_v - lo], [hi - or_v]], fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.5, markersize=6)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m[0] for m in models], fontsize=8.2)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 5.0)
    ax.set_xlabel("Odds Ratio (OR) for Clean-QC Corrugation Detection (95% CI)")
    ax.set_title("Controlled Morphological (BPX) and Companion Effect Sizes ($N_{\\mathrm{clean}}=478$)")
    fig.savefig(os.path.join(IMG_OUT_DIR, "fig5_controlled_forest.pdf"))
    plt.close(fig)

def plot_fig_magB_diagnostics(df):
    """Appendix C (MC13): Updated B-band luminosity scaling + per-galaxy upper limits."""
    clean = df[(df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)].copy()
    d = clean["Dist_Mpc"].values
    mb = pd.to_numeric(clean["13_MAG_LEDA"], errors="coerce") - 5.0 * np.log10(np.maximum(d, 0.1) * 1e5)
    r25_kpc = 0.5 * clean["09_D25_LEDA"].values * 60.0 * clean["kpc_per_arcsec"].values
    az = clean["M7_Tractor_Amp_kpc"].values
    ulim = clean["Az_UpperLimit_kpc"].values
    g = clean["Wave_Grade"].values
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    plt.subplots_adjust(wspace=0.26, left=0.07, right=0.98, top=0.90, bottom=0.15)
    m_null = (g == "Null") & np.isfinite(mb)
    m_gb = (g == "Grade_B") & np.isfinite(mb)
    m_ga = (g == "Grade_A") & np.isfinite(mb)
    ax1.scatter(mb[m_null], ulim[m_null], marker="v", c="#b0b5bd", s=16, alpha=0.55, label="Null 0.75px Upper Limits (N=450)")
    ax1.scatter(mb[m_gb], az[m_gb], marker="s", c="#0072b2", s=30, label="Grade_B (N=23)")
    ax1.scatter(mb[m_ga], az[m_ga], marker="*", c="#d55e00", s=105, zorder=6, label="Grade_A (N=5)")
    ax1.invert_xaxis()
    ax1.set_yscale("log")
    ax1.set_xlabel("Absolute Magnitude $M_B$ [mag] (Brighter $\\rightarrow$)")
    ax1.set_ylabel("Amplitude $A_{z,85}$ or Upper Limit [kpc]")
    ax1.set_title("(a) Detections + Upper Limits vs. $M_B$ ($\\rho_{\\mathrm{partial}}=-0.022$)")
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax2.scatter(mb[m_null], ulim[m_null] / np.maximum(r25_kpc[m_null], 0.5), marker="v", c="#b0b5bd", s=16, alpha=0.55, label="Null Limits / $R_{25}$")
    ax2.scatter(mb[m_gb], az[m_gb] / np.maximum(r25_kpc[m_gb], 0.5), marker="s", c="#0072b2", s=30, label="Grade_B $A_z / R_{25}$")
    ax2.scatter(mb[m_ga], az[m_ga] / np.maximum(r25_kpc[m_ga], 0.5), marker="*", c="#d55e00", s=95, label="Grade_A $A_z / R_{25}$")
    ax2.invert_xaxis()
    ax2.set_yscale("log")
    ax2.set_xlabel("Absolute Magnitude $M_B$ [mag] (Brighter $\\rightarrow$)")
    ax2.set_ylabel("Size-Normalised Amplitude $A_{z,85} / R_{25}$")
    ax2.set_title("(b) Scale-Normalised $A_{z,85}/R_{25}$ vs. $M_B$ ($\\rho_{\\mathrm{partial}}=+0.106$)")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True)
    fig.savefig(os.path.join(IMG_OUT_DIR, "fig_magB_diagnostics.pdf"))
    plt.close(fig)

def main():
    print("==================================================================")
    print("   GENERATING ALL 7 REVISED PUBLICATION FIGURES (300 DPI PDF)     ")
    print("==================================================================\n")
    df = pd.read_csv(cfg.RESULTS_CSV)
    heldout_df = pd.read_csv(os.path.join(cfg.WORK_DIR, "validation_heldout_test.csv"))
    with open(os.path.join(cfg.WORK_DIR, "validation_sims_summary.json"), "r", encoding="utf-8") as jf:
        sim_sum = json.load(jf)
    with open(os.path.join(cfg.WORK_DIR, "revised_stats_bundle.json"), "r", encoding="utf-8") as jf:
        stats_bundle = json.load(jf)
    print("   [1/7] Plotting Fig. 1 (Selection Truncation & Malmquist Wedge)...")
    plot_fig1_selection_truncation(df)
    print("   [2/7] Plotting Fig. 2 (PA_FL Refinement & Held-Out ROC/Completeness)...")
    plot_fig2_validation_pa_roc(df, heldout_df, sim_sum)
    print("   [3/7] Plotting Fig. 3 (Calibrated Amplitude & Untruncated Wavelength)...")
    plot_fig3_amp_wl_attenuation(df, sim_sum)
    print("   [4/7] Plotting Fig. 4 (Main-Text 6-Column Examples: UGC10288, NGC5965, NGC1507, NGC5470)...")
    plot_example_atlas_6col(df, [626886, 1208304, 365200, 441581], os.path.join(IMG_OUT_DIR, "fig4_main_examples_6col.pdf"))
    print("   [5/7] Plotting Fig. 5 (Controlled Forest Plot for BPX & Companions)...")
    plot_fig5_controlled_forest(stats_bundle)
    print("   [6/7] Plotting Fig. B.1 (Appendix B Remaining Grade_A Atlas: NGC7090, NGC4206, NGC5907)...")
    plot_example_atlas_6col(df, [1147855, 715711, 1409117], os.path.join(IMG_OUT_DIR, "figB1_remaining_gradeA_atlas.pdf"))
    print("   [7/7] Plotting Fig. C.1 (Appendix C Controlled Luminosity Scaling & Upper Limits)...")
    plot_fig_magB_diagnostics(df)
    print("\n>>> All 7 Publication Figures Generated Successfully in:", IMG_OUT_DIR)

if __name__ == "__main__":
    main()

