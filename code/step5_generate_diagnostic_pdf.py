import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
import pipeline_config as cfg

ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")


def nan_gaussian(img, sigma=1.2):
    """NaN-safe 2D Gaussian filter."""
    mask = np.isnan(img)
    if not np.any(mask):
        return gaussian_filter(img, sigma=sigma)
    filled = np.where(mask, 0.0, img)
    weights = np.where(mask, 0.0, 1.0)
    sw = gaussian_filter(weights, sigma=sigma)
    return np.where(sw > 0.1, gaussian_filter(filled, sigma=sigma) / np.maximum(sw, 1e-8), np.nan)


def extract_wave_profile(data_2d, model_2d, r_in, r_out, zh_band=8):
    """Two-stage matched-scale wave profile matching Step 4 identically."""
    smooth_data = nan_gaussian(data_2d, sigma=1.2)
    ny, nx = smooth_data.shape
    my, mx = ny // 2, nx // 2
    zh = min(zh_band, my - 2)
    zc = np.arange(-zh, zh + 1, dtype=float)

    finite_pix = smooth_data[np.isfinite(smooth_data)]
    if finite_pix.size == 0:
        return np.array([]), np.array([]), np.array([]), np.array([], dtype=int), np.array([], dtype=int)
    _, _, sky_std = sigma_clipped_stats(finite_pix, sigma=3.0, maxiters=5)
    sky_floor = 1.5 * max(float(sky_std), 1e-7)

    r_cols, z0_vals = [], []
    max_dx = min(int(r_out), mx - 3)
    min_dx = max(3, int(r_in))

    for dx in range(-max_dx, max_dx + 1):
        if abs(dx) < min_dx:
            continue
        img_col = smooth_data[my - zh:my + zh + 1, mx + dx]
        if np.all(np.isnan(img_col)):
            continue
        img_pos = np.clip(np.nan_to_num(img_col, nan=0.0) - sky_floor, 0.0, None)
        tot_img = float(np.sum(img_pos))
        if tot_img <= 0:
            continue
        z_data = float(np.sum(zc * img_pos) / tot_img)

        mod_col = model_2d[my - zh:my + zh + 1, mx + dx]
        mod_pos = np.clip(np.nan_to_num(mod_col, nan=0.0) - sky_floor, 0.0, None)
        tot_mod = float(np.sum(mod_pos))
        z_model = float(np.sum(zc * mod_pos) / tot_mod) if tot_mod > 0 else 0.0

        r_cols.append(dx)
        z0_vals.append(z_data - z_model)

    if len(r_cols) < 10:
        return np.array([]), np.array([]), np.array([]), np.array([], dtype=int), np.array([], dtype=int)

    r_arr = np.array(r_cols, dtype=float)
    z0_raw = np.array(z0_vals, dtype=float)
    r25_est = max(20.0, float(r_out) / 0.85)
    smooth_sig = max(1.8, 0.025 * r25_est)
    min_pk_dist = max(5, int(0.06 * r25_est))

    z0_psf = gaussian_filter(z0_raw, sigma=1.5)
    s_p, i_p = np.polyfit(r_arr, z0_psf, 1)
    z0_psf_detrend = z0_psf - (s_p * r_arr + i_p)

    z0_macro = gaussian_filter(z0_raw, sigma=smooth_sig)
    s_m, i_m = np.polyfit(r_arr, z0_macro, 1)
    z0_macro_detrend = z0_macro - (s_m * r_arr + i_m)

    pks, _ = find_peaks(z0_macro_detrend, prominence=0.14, distance=min_pk_dist)
    trs, _ = find_peaks(-z0_macro_detrend, prominence=0.14, distance=min_pk_dist)
    return r_arr, z0_psf_detrend, z0_macro_detrend, pks, trs


def render_galaxy_page(pdf, row, thr_m7_px):
    """Renders a 4-panel physical-kpc verification figure for one galaxy into pdf."""
    sid = str(int(row["01_SGA_ID"]))
    name = str(row["02_SGA_GALAXY"])
    cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
    if not os.path.exists(cube_path):
        return False

    pixscale = float(row.get("Pixscale_Used", cfg.NATIVE_PIXSCALE))
    kpc_arcsec = float(row["kpc_per_arcsec"])
    kpc_per_px = pixscale * kpc_arcsec
    d25 = float(row["09_D25_LEDA"])
    r25_px = (0.5 * d25 * 60.0) / pixscale
    bpx_class = str(row.get("BPX_Class", "Other"))
    r_in = (0.36 * r25_px) if bpx_class in ("Box", "Peanut", "X-shaped") else (0.15 * r25_px)
    r_out = 0.85 * r25_px

    layers = {}
    ordered_names = ["G", "R", "Z", "G_IVAR", "R_IVAR", "Z_IVAR", "G_MODEL", "R_MODEL", "Z_MODEL"]
    with fits.open(cube_path, memmap=False) as hdul:
        img_hdus = [hdu for hdu in hdul if hdu.data is not None]
        for idx_h, hdu in enumerate(img_hdus):
            key = hdu.name.strip().upper() if hdu.name and hdu.name.strip() != "PRIMARY" else ""
            if key:
                layers[key] = hdu.data.astype(float)
            if idx_h < len(ordered_names):
                layers.setdefault(ordered_names[idx_h], hdu.data.astype(float))

    if "Z" not in layers or "Z_MODEL" not in layers:
        return False

    z_img = layers["Z"]
    z_mod = layers["Z_MODEL"]
    z_res = z_img - z_mod
    ny, nx = z_img.shape
    my, mx = ny // 2, nx // 2

    half_w = min(mx - 1, max(40, int(1.05 * r25_px)))
    half_h = min(my - 1, max(20, int(0.35 * r25_px)))
    z_crop = z_img[my - half_h:my + half_h + 1, mx - half_w:mx + half_w + 1]
    res_crop = z_res[my - half_h:my + half_h + 1, mx - half_w:mx + half_w + 1]

    extent_kpc = [-half_w * kpc_per_px, half_w * kpc_per_px, -half_h * kpc_per_px, half_h * kpc_per_px]
    r_in_kpc = r_in * kpc_per_px
    r_out_kpc = r_out * kpc_per_px

    _, _, sky_std = sigma_clipped_stats(np.nan_to_num(z_img, nan=0.0), sigma=3.0, maxiters=5)
    sky_std = max(float(sky_std), 1e-6)

    r_px, z0_psf_px, z0_macro_px, pks, trs = extract_wave_profile(z_img, z_mod, r_in, r_out, zh_band=8)
    r_kpc = r_px * kpc_per_px
    z0_psf_kpc = z0_psf_px * kpc_per_px
    z0_macro_kpc = z0_macro_px * kpc_per_px
    thr_m7_kpc = thr_m7_px * kpc_per_px

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.08, right=0.96, hspace=0.34, wspace=0.25)

    grade = str(row.get("Wave_Grade", "Null"))
    dist_mpc = float(row["Dist_Mpc"])
    dist_src = str(row.get("Dist_Source", "LEDA"))
    pa_fl = float(row.get("PA_FourierLaguerre", row["28_PA"]))
    dpa = float(row.get("PA_Diff_deg", 0.0))
    qc_flag = str(row.get("Step3_QC_Flag", "OK"))
    snr_z = float(row.get("Disk_SNR_z", 0.0))
    wave_snr = float(row.get("M7_Wave_SNR", 0.0))
    comps = int(row.get("M6_Companions_100kpc", 0))
    in_egips = bool(row.get("in_EGIPS", False))

    fig.suptitle(
        f"[{grade} | {wave_snr:.1f} sigma] {name} (SGA {sid})  |  D = {dist_mpc:.1f} Mpc ({dist_src})  |  "
        f"PA_FL = {pa_fl:.2f} deg (dPA={dpa:.2f} deg)\n"
        f"BPX = {bpx_class}  |  Disk SNR_z = {snr_z:.1f}  |  QC = {qc_flag}  |  "
        f"3D Companions (<=100 kpc) = {comps}  |  EGIPS = {in_egips}",
        fontsize=10.5, fontweight="bold"
    )

    ax1 = axes.flat.__getitem__(0)
    disp_z = np.arcsinh(np.nan_to_num(z_crop, nan=0.0) / (3.0 * sky_std))
    cmap1 = plt.cm.magma.copy()
    cmap1.set_bad(color="0.25")
    ax1.imshow(np.ma.masked_invalid(z_crop) * 0 + disp_z, origin="lower", extent=extent_kpc, cmap=cmap1, aspect="auto")
    ax1.axhline(0.0, color="cyan", ls="--", lw=0.8, alpha=0.8)
    for sgn in (-1, 1):
        ax1.axvline(sgn * r_in_kpc, color="lime", ls=":", lw=0.9)
        ax1.axvline(sgn * r_out_kpc, color="white", ls=":", lw=0.8)
    ax1.set_title("1. Star-Masked DESI DR11 z-Band (asinh)", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Major Axis R [kpc]", fontsize=8.5)
    ax1.set_ylabel("Vertical Height z [kpc]", fontsize=8.5)
    ax2 = axes.flat.__getitem__(1)
    vmax_res = 6.0 * sky_std
    cmap2 = plt.cm.RdBu_r.copy()
    cmap2.set_bad(color="0.30")
    ax2.imshow(np.ma.masked_invalid(res_crop), origin="lower", extent=extent_kpc,
               cmap=cmap2, vmin=-vmax_res, vmax=vmax_res, aspect="auto")
    ax2.axhline(0.0, color="k", ls="--", lw=0.7, alpha=0.6)
    if len(r_kpc) > 0:
        for side_mask in (r_kpc < 0, r_kpc > 0):
            if np.any(side_mask):
                ax2.plot(r_kpc[side_mask], z0_psf_kpc[side_mask], color="gold", lw=1.6)
    ax2.set_title("2. Tractor 2D Residual (Data - Model) + Wave Trace", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Major Axis R [kpc]", fontsize=8.5)
    ax2.set_ylabel("Vertical Height z [kpc]", fontsize=8.5)

    ax3 = axes.flat.__getitem__(2)
    ax3.axhspan(-thr_m7_kpc, thr_m7_kpc, color="gray", alpha=0.20, label=f"3*sigma_MAD Floor (+/-{thr_m7_kpc:.3f} kpc)")
    ax3.axhline(0.0, color="k", ls="--", lw=0.8)
    for sgn in (-1, 1):
        ax3.axvline(sgn * r_in_kpc, color="green", ls=":", lw=0.9)
    if len(r_kpc) > 0:
        for idx_s, side_mask in enumerate((r_kpc < 0, r_kpc > 0)):
            if np.any(side_mask):
                ax3.plot(r_kpc[side_mask], z0_psf_kpc[side_mask], color="navy", lw=1.6,
                         label="PSF-Scale Trace (Az)" if idx_s == 0 else None)
                ax3.plot(r_kpc[side_mask], z0_macro_kpc[side_mask], color="darkorange", ls="--", lw=1.3,
                         label="Macro Mode (0.025 R25)" if idx_s == 0 else None)
        if len(pks) > 0:
            ax3.scatter(r_kpc[pks], z0_psf_kpc[pks], color="crimson", zorder=5, s=32,
                        label=f"Extrema ({len(pks)+len(trs)})")
        if len(trs) > 0:
            ax3.scatter(r_kpc[trs], z0_psf_kpc[trs], color="crimson", zorder=5, s=32)

    amp_kpc = float(row.get("M7_Tractor_Amp_kpc", 0.0))
    amp_err_kpc = float(row.get("M7_Amp_Err_kpc", 0.0))
    wl_kpc = row.get("M7_Wavelength_kpc", np.nan)
    wl_err = row.get("M7_WL_Err_kpc", np.nan)
    if pd.notna(wl_kpc) and pd.notna(wl_err):
        wl_str = f"{float(wl_kpc):.2f} +/- {float(wl_err):.2f} kpc"
    elif pd.notna(wl_kpc):
        wl_str = f"{float(wl_kpc):.2f} kpc"
    else:
        wl_str = "N/A"

    ax3.set_title(f"3. Wave Profile: Az = {amp_kpc:.3f} +/- {amp_err_kpc:.3f} kpc | WL = {wl_str}", fontsize=9.2, fontweight="bold")
    ax3.set_xlabel("Major Axis R [kpc]", fontsize=8.5)
    ax3.set_ylabel("Vertical Midplane Shift z0 [kpc]", fontsize=8.5)
    ax3.legend(loc="upper right", fontsize=7.2)
    ax3.grid(True, alpha=0.25)

    ax4 = axes.flat.__getitem__(3)
    ax4.axis("off")
    amp_px = float(row.get("M7_Tractor_Amp_px", 0.0))
    amp_err_px = float(row.get("M7_Amp_Err_px", 0.0))
    summary_lines = [
        ("M1 (g-r) Unsharp RMS", f"{row.get('M1_gr_unsharp', 0.0):.4f} mag"),
        ("M2 z-Band Fourier m=1/m=0", f"{row.get('M2_z_fourier_m1', 0.0):.4f}"),
        ("M3 2D Exp Residual RMS", f"{row.get('M3_exp2d_resid', 0.0):.4f} sigma"),
        ("M4 Vertical hz Slicing", f"{row.get('M4_hz_slice_asym', 0.0):.4f}"),
        ("M5 (g-z) Color Asym", f"{row.get('M5_gz_color_m1', 0.0):.4f} mag"),
        ("M6 3D Companions (<=100 kpc)", f"{comps} (min sep: {row.get('M6_Closest_Sep_kpc', 'None')} kpc)"),
        ("M7 Tractor Amp [px]", f"{amp_px:.3f} +/- {amp_err_px:.3f} px ({wave_snr:.1f} sigma)"),
        ("M7 Physical Amp [kpc]", f"{amp_kpc:.3f} +/- {amp_err_kpc:.3f} kpc"),
        ("M7 Coherent Extrema / WL", f"{int(row.get('M7_Coherent_Crests', 0))} crests / {wl_str}"),
        ("M8 Multi-Band g-z Tension", f"{row.get('M8_Tractor_gz_Tension', 0.0):.4f} px"),
    ]
    y_pos = 0.92
    ax4.text(0.02, 0.98, "4. Eight-Method Diagnostic Summary & Uncertainties", fontsize=9.5, fontweight="bold", va="top")
    for label, val in summary_lines:
        ax4.text(0.03, y_pos, f"{label}:", fontsize=8.1, fontweight="bold", va="top")
        ax4.text(0.55, y_pos, val, fontsize=8.1, family="monospace", va="top")
        y_pos -= 0.088

    pdf.savefig(fig)
    plt.close(fig)
    return True


def build_pdf_for_subset(sub_df, out_pdf_path, thr_m7_px, max_pages=60):
    """Compiles a multi-page PDF atlas for a graded subset of candidates."""
    if sub_df.empty:
        return 0
    to_plot = sub_df.head(max_pages)
    rendered = 0
    with PdfPages(out_pdf_path) as pdf:
        for _, row in to_plot.iterrows():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if render_galaxy_page(pdf, row, thr_m7_px):
                    rendered += 1
    return rendered


def main():
    print("==================================================================")
    print("   STAGE 5: PHYSICAL-KPC DIAGNOSTIC PDF ATLAS GENERATOR           ")
    print("==================================================================\n")

    if not os.path.exists(cfg.RESULTS_CSV):
        print(f"Missing {cfg.RESULTS_CSV}. Run step4_run_all_8_methods.py first.")
        return

    df = pd.read_csv(cfg.RESULTS_CSV)
    os.makedirs(cfg.PLOTS_DIR, exist_ok=True)
    thr_m7_px = float(next(iter(df["M7_Thresh_3MAD_px"]))) if "M7_Thresh_3MAD_px" in df.columns and len(df) > 0 else 0.30

    for grade_name, max_pg in [("Grade_A", 100), ("Grade_B", 100), ("Grade_C", 40)]:
        sub = df[df["Wave_Grade"] == grade_name]
        if len(sub) == 0:
            print(f"   - {grade_name}: 0 candidates (skipped)")
            continue
        pdf_path = os.path.join(cfg.PLOTS_DIR, f"Iter2_{grade_name}_Atlas.pdf")
        n_pages = build_pdf_for_subset(sub, pdf_path, thr_m7_px, max_pages=max_pg)
        print(f"   -> {grade_name:<8}: Rendered {n_pages:>3} pages into {pdf_path}")

    top_ab = df[df["Wave_Grade"].isin(["Grade_A", "Grade_B"])].head(25)
    if len(top_ab) > 0:
        summary_pdf = os.path.join(cfg.PLOTS_DIR, "DESI_DR11_Top25_Golden_Summary.pdf")
        n_top = build_pdf_for_subset(top_ab, summary_pdf, thr_m7_px, max_pages=25)
        print(f"   -> Golden Top-25: Rendered {n_top:>3} pages into {summary_pdf}")

    print(f"\n>>> Stage 5 Complete! All diagnostic PDFs saved in:\n    {cfg.PLOTS_DIR}")


if __name__ == "__main__":
    main()
