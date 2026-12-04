import os
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
import pipeline_config as cfg

ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")
PREPROC_CSV = os.path.join(cfg.WORK_DIR, "sga_preprocessed_master.csv")


def nan_gaussian(img, sigma=1.5):
    """NaN-safe 2D Gaussian filter."""
    mask = np.isnan(img)
    if not np.any(mask):
        return gaussian_filter(img, sigma=sigma)
    filled = np.where(mask, 0.0, img)
    weights = np.where(mask, 0.0, 1.0)
    sw = gaussian_filter(weights, sigma=sigma)
    return np.where(sw > 0.1, gaussian_filter(filled, sigma=sigma) / np.maximum(sw, 1e-8), np.nan)


def trace_vertical_wave(data_2d, model_2d, r_in, r_out, zh_band=8):
    """
    Two-stage matched-scale wave decomposition:
      1. Macro-filter (0.025*R25) locates clean global crests/troughs & wavelength.
      2. PSF-scale trace (sigma=1.5 px) measures unattenuated peak amplitude at extrema.
    """
    smooth_data = nan_gaussian(data_2d, sigma=1.2)
    ny, nx = smooth_data.shape
    my, mx = ny // 2, nx // 2
    zh = min(zh_band, my - 2)
    zc = np.arange(-zh, zh + 1, dtype=float)

    finite_pix = smooth_data[np.isfinite(smooth_data)]
    if finite_pix.size == 0:
        return np.array([]), np.array([]), 0.0, 0, np.nan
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
        return np.array([]), np.array([]), 0.0, 0, np.nan

    r_arr = np.array(r_cols, dtype=float)
    z0_raw = np.array(z0_vals, dtype=float)
    r25_est = max(20.0, float(r_out) / 0.85)
    smooth_sig = max(1.8, 0.025 * r25_est)
    min_pk_dist = max(5, int(0.06 * r25_est))

    # Stage B curve: Lightly regularized PSF-scale trace (sigma=1.5 px, zero wave damping)
    z0_psf = gaussian_filter(z0_raw, sigma=1.5)
    s_p, i_p = np.polyfit(r_arr, z0_psf, 1)
    z0_psf_detrend = z0_psf - (s_p * r_arr + i_p)

    # Stage A curve: Scale-invariant macro-filter strictly for clean mode localization
    z0_macro = gaussian_filter(z0_raw, sigma=smooth_sig)
    s_m, i_m = np.polyfit(r_arr, z0_macro, 1)
    z0_macro_detrend = z0_macro - (s_m * r_arr + i_m)

    pks, _ = find_peaks(z0_macro_detrend, prominence=0.14, distance=min_pk_dist)
    trs, _ = find_peaks(-z0_macro_detrend, prominence=0.14, distance=min_pk_dist)
    crests = int(len(pks) + len(trs))
    extrema_idx = np.concatenate([pks, trs]) if crests > 0 else np.array([], dtype=int)

    if len(extrema_idx) >= 3:
        amp_px = float(np.percentile(np.abs(z0_psf_detrend[extrema_idx]), 85))
    else:
        amp_px = float(np.percentile(np.abs(z0_psf_detrend), 95))

    spacings = []
    if len(pks) >= 2:
        spacings.extend(np.diff(r_arr[pks]))
    if len(trs) >= 2:
        spacings.extend(np.diff(r_arr[trs]))
    dom_wl_px = float(np.median(spacings)) if spacings else np.nan

    return r_arr, z0_psf_detrend, round(amp_px, 4), crests, dom_wl_px


def evaluate_galaxy_8methods(row_dict):
    """Runs Methods 1-5 & 7-8 + Z_IVAR Monte Carlo & Distance Uncertainty Propagation."""
    sid = str(int(row_dict["01_SGA_ID"]))
    cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
    if not os.path.exists(cube_path):
        return None

    pixscale = float(row_dict.get("Pixscale_Used", cfg.NATIVE_PIXSCALE))
    kpc_arcsec = float(row_dict["kpc_per_arcsec"])
    d25 = float(row_dict["09_D25_LEDA"])
    r25_px = (0.5 * d25 * 60.0) / pixscale
    bpx_class = str(row_dict.get("BPX_Class", "Other"))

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

    if not all(k in layers for k in ["G", "R", "Z", "G_MODEL", "Z_MODEL"]):
        return None

    g_img, r_img, z_img = layers["G"], layers["R"], layers["Z"]
    g_mod, z_mod = layers["G_MODEL"], layers["Z_MODEL"]
    ny, nx = z_img.shape
    my, mx = ny // 2, nx // 2
    yy, xx = np.indices(z_img.shape)
    dx_map = np.abs(xx - mx)
    dy_map = np.abs(yy - my)

    _, _, z_sky = sigma_clipped_stats(np.nan_to_num(z_img, nan=0.0), sigma=3.0, maxiters=5)
    z_sky = max(float(z_sky), 1e-5)
    _, _, g_sky = sigma_clipped_stats(np.nan_to_num(g_img, nan=0.0), sigma=3.0, maxiters=5)
    g_sky = max(float(g_sky), 1e-5)

    disk_zone = (dx_map >= r_in) & (dx_map <= r_out) & (dy_map <= max(5, int(0.12 * r25_px)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        # M1: (g - r) Unsharp Mask RMS
        valid_gr = (g_img > 2.0 * g_sky) & (r_img > 2.0 * z_sky)
        gr_color = np.where(valid_gr, -2.5 * np.log10(np.clip(g_img / np.maximum(r_img, 1e-5), 1e-3, 1e3)), np.nan)
        gr_smooth = nan_gaussian(gr_color, sigma=10.0)
        m1_val = float(np.nanstd((gr_color - gr_smooth)[disk_zone])) if np.any(disk_zone) else 0.0

        # M2: z-band Azimuthal m=1 / m=0 Fourier Asymmetry
        left_z = z_img[my - 4:my + 5, max(0, mx - int(r_out)):max(1, mx - int(r_in))]
        right_z = z_img[my - 4:my + 5, min(nx - 1, mx + int(r_in)):min(nx, mx + int(r_out))][:, ::-1]
        _, w_left = left_z.shape
        _, w_right = right_z.shape
        w_m2 = min(w_left, w_right)
        if w_m2 > 4:
            l_p = np.nanmean(left_z[:, :w_m2], axis=0)
            r_p = np.nanmean(right_z[:, :w_m2], axis=0)
            m2_val = float(np.nanmean(np.abs(l_p - r_p) / (np.abs(l_p + r_p) + z_sky)))
        else:
            m2_val = 0.0

        # M3: 2D Exponential Disk Residual Normalized RMS
        z_smooth = nan_gaussian(z_img, sigma=8.0)
        m3_val = float(np.nanstd((z_img - z_smooth)[disk_zone]) / z_sky) if np.any(disk_zone) else 0.0

        # M4: Vertical Scale-Height hz Slicing Asymmetry (+/- 3 px)
        up_sl = z_img[max(0, my + 2):min(ny, my + 5), :]
        lo_sl = z_img[max(0, my - 4):min(ny, my - 1), :]
        mid_sl = z_img[max(0, my - 1):min(ny, my + 2), :]
        cols_ok = (np.arange(nx) >= mx - r_out) & (np.arange(nx) <= mx + r_out) & (np.abs(np.arange(nx) - mx) >= r_in)
        if np.any(cols_ok):
            up_1d = np.nanmean(up_sl[:, cols_ok], axis=0)
            lo_1d = np.nanmean(lo_sl[:, cols_ok], axis=0)
            mid_1d = np.maximum(np.nanmean(mid_sl[:, cols_ok], axis=0), z_sky)
            m4_val = float(np.nanstd((up_1d - lo_1d) / mid_1d))
        else:
            m4_val = 0.0

        # M5: (g - z) Color Asymmetry
        valid_gz = (g_img > 2.0 * g_sky) & (z_img > 2.0 * z_sky)
        gz_color = np.where(valid_gz, -2.5 * np.log10(np.clip(g_img / np.maximum(z_img, 1e-5), 1e-3, 1e3)), np.nan)
        gz_up = gz_color[max(0, my + 1):min(ny, my + 5), :]
        gz_lo = gz_color[max(0, my - 4):min(ny, my), :]
        m5_val = float(np.nanstd(np.nanmean(gz_up[:, cols_ok], axis=0) - np.nanmean(gz_lo[:, cols_ok], axis=0))) if np.any(cols_ok) else 0.0

        # M7: Tractor 2D Residual (z_img vs z_model) Two-Stage Vertical Wave Trace
        r_z, z0_z, amp_z_px, crests_z, wl_z_px = trace_vertical_wave(z_img, z_mod, r_in, r_out, zh_band=8)

        # M8: Multi-Band Tractor Geometric Tension (g_img vs z_img vertical wave trace)
        r_g, z0_g, amp_g_px, _, _ = trace_vertical_wave(g_img, g_mod, r_in, r_out, zh_band=8)
        if len(r_z) > 5 and len(r_g) == len(r_z):
            m8_val = float(np.std(z0_g - z0_z))
        else:
            m8_val = float(abs(amp_g_px - amp_z_px))

        # Monte Carlo Photometric + Distance Error Propagation using Z_IVAR
        z_ivar = layers.get("Z_IVAR", None)
        if z_ivar is not None:
            pix_sigma = np.where((z_ivar > 0) & np.isfinite(z_ivar), 1.0 / np.sqrt(np.maximum(z_ivar, 1e-12)), z_sky)
        else:
            pix_sigma = np.full_like(z_img, z_sky)

        rng = np.random.default_rng(int(sid))
        mc_amps, mc_wls = [], []
        if amp_z_px > 0:
            for _ in range(500):
                z_pert = z_img + rng.normal(0.0, pix_sigma)
                _, _, a_mc, _, wl_mc = trace_vertical_wave(z_pert, z_mod, r_in, r_out, zh_band=8)
                mc_amps.append(a_mc)
                if np.isfinite(wl_mc):
                    mc_wls.append(wl_mc)

        amp_err_px = float(np.std(mc_amps)) if len(mc_amps) >= 5 else 0.05
        if len(mc_wls) >= 5:
            wl_med = float(np.median(mc_wls))
            wl_err_px = 1.4826 * float(np.median(np.abs(np.array(mc_wls) - wl_med)))
        else:
            wl_err_px = np.nan

        dist_mpc = float(row_dict["Dist_Mpc"])
        dist_src = str(row_dict.get("Dist_Source", "LEDA"))
        if "CF4" in dist_src:
            frac_dist_err = 0.08
        else:
            cz_est = max(500.0, dist_mpc * cfg.H0_KMS_MPC)
            frac_dist_err = float(np.hypot(250.0 / cz_est, 0.05))

    amp_z_kpc = amp_z_px * pixscale * kpc_arcsec
    amp_err_kpc = float(np.hypot(amp_err_px * pixscale * kpc_arcsec, amp_z_kpc * frac_dist_err))
    wl_z_kpc = wl_z_px * pixscale * kpc_arcsec if np.isfinite(wl_z_px) else np.nan
    wl_err_kpc = (
        float(np.hypot(wl_err_px * pixscale * kpc_arcsec, wl_z_kpc * frac_dist_err))
        if (np.isfinite(wl_z_kpc) and np.isfinite(wl_err_px))
        else (float(wl_z_kpc * frac_dist_err) if np.isfinite(wl_z_kpc) else np.nan)
    )

    return {
        "01_SGA_ID": int(sid),
        "M1_gr_unsharp": round(np.nan_to_num(m1_val, nan=0.0), 4),
        "M2_z_fourier_m1": round(np.nan_to_num(m2_val, nan=0.0), 4),
        "M3_exp2d_resid": round(np.nan_to_num(m3_val, nan=0.0), 4),
        "M4_hz_slice_asym": round(np.nan_to_num(m4_val, nan=0.0), 4),
        "M5_gz_color_m1": round(np.nan_to_num(m5_val, nan=0.0), 4),
        "M7_Tractor_Amp_px": round(amp_z_px, 4),
        "M7_Amp_Err_px": round(amp_err_px, 4),
        "M7_Tractor_Amp_kpc": round(amp_z_kpc, 4),
        "M7_Amp_Err_kpc": round(amp_err_kpc, 4),
        "M7_Coherent_Crests": crests_z,
        "M7_Wavelength_kpc": round(wl_z_kpc, 3) if np.isfinite(wl_z_kpc) else np.nan,
        "M7_WL_Err_kpc": round(wl_err_kpc, 3) if np.isfinite(wl_err_kpc) else np.nan,
        "M8_Tractor_gz_Tension": round(np.nan_to_num(m8_val, nan=0.0), 4)
    }


def mad_threshold(series, sigma_mult=3.0):
    """Computes Median + sigma_mult * 1.4826 * MAD non-parametric threshold."""
    vals = pd.to_numeric(series, errors="coerce").dropna().values
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma_mad = 1.4826 * mad
    return med, sigma_mad, med + sigma_mult * sigma_mad


def main():
    print("==================================================================")
    print("   STAGE 4: TWO-STAGE WAVE EXTRACTION, UNCERTAINTIES & GRADING    ")
    print("==================================================================\n")

    if not os.path.exists(PREPROC_CSV):
        print(f"Missing {PREPROC_CSV}. Run step3_preprocess_cube.py first.")
        return

    df = pd.read_csv(PREPROC_CSV)
    tasks = [row.to_dict() for _, row in df.iterrows()]
    n_workers = max(1, cpu_count() - 2)
    print(f"Evaluating 8 methods + IVAR Monte Carlo errors across {len(tasks)} cubes ({n_workers} cores)...")

    rows = []
    checked = 0
    with Pool(processes=n_workers) as pool:
        for res in pool.imap_unordered(evaluate_galaxy_8methods, tasks, chunksize=4):
            checked += 1
            if res is not None:
                rows.append(res)
            if checked % 50 == 0 or checked == len(tasks):
                print(f"   -> Evaluated {checked}/{len(tasks)} cubes...", flush=True)

    res_df = pd.DataFrame(rows)
    merged = pd.merge(df, res_df, on="01_SGA_ID", how="inner")

    qc_clean_mask = (merged["Step3_QC_Flag"] == "OK") & (merged["Disk_SNR_z"] >= 10.0)
    cal_df = merged[qc_clean_mask] if qc_clean_mask.sum() >= 20 else merged

    med_m7, sig_m7, thr_m7 = mad_threshold(cal_df["M7_Tractor_Amp_px"], sigma_mult=3.0)
    med_m8, sig_m8, thr_m8 = mad_threshold(cal_df["M8_Tractor_gz_Tension"], sigma_mult=3.0)
    med_m2, sig_m2, thr_m2 = mad_threshold(cal_df["M2_z_fourier_m1"], sigma_mult=3.0)

    merged["M7_Thresh_3MAD_px"] = round(thr_m7, 4)
    merged["M8_Thresh_3MAD_px"] = round(thr_m8, 4)
    merged["M7_Wave_SNR"] = np.round(merged["M7_Tractor_Amp_px"] / max(sig_m7, 1e-4), 2)

    m7_sig = (merged["M7_Tractor_Amp_px"] >= thr_m7) & (merged["M7_Coherent_Crests"] >= 3)
    m8_sig = merged["M8_Tractor_gz_Tension"] >= thr_m8
    m2_sig = merged["M2_z_fourier_m1"] >= thr_m2
    is_clean = (merged["Step3_QC_Flag"] == "OK") & (merged["Disk_SNR_z"] >= 10.0)
    amp_snr_ok = merged["M7_Tractor_Amp_kpc"] >= 2.0 * merged["M7_Amp_Err_kpc"]

    grades = []
    for idx in range(len(merged)):
        if m7_sig.iloc[idx] and is_clean.iloc[idx] and amp_snr_ok.iloc[idx] and (m8_sig.iloc[idx] or m2_sig.iloc[idx]):
            grades.append("Grade_A")
        elif m7_sig.iloc[idx] and is_clean.iloc[idx]:
            grades.append("Grade_B")
        elif m7_sig.iloc[idx]:
            grades.append("Grade_C")
        else:
            grades.append("Null")

    merged["Wave_Grade"] = grades
    grade_order = {"Grade_A": 0, "Grade_B": 1, "Grade_C": 2, "Null": 3}
    merged["_g_rank"] = merged["Wave_Grade"].map(grade_order)
    merged = merged.sort_values(by=["_g_rank", "M7_Tractor_Amp_px"], ascending=[True, False]).drop(columns=["_g_rank"])
    merged.to_csv(cfg.RESULTS_CSV, index=False)

    print(f"\n>>> Stage 4 Complete! Evaluated {len(merged)} galaxies.")
    print(f"    - M7 Tractor Zero-Point : Median={med_m7:.4f} px | sigma_MAD={sig_m7:.4f} px | 3*sigma_MAD={thr_m7:.4f} px")
    print(f"    - M8 Multi-Band Tension : Median={med_m8:.4f} px | sigma_MAD={sig_m8:.4f} px | 3*sigma_MAD={thr_m8:.4f} px")
    print("\n    Grade Breakdown:")
    for g in ["Grade_A", "Grade_B", "Grade_C", "Null"]:
        cnt = int((merged["Wave_Grade"] == g).sum())
        print(f"      - {g:<8} : {cnt:>4} ({100.0 * cnt / max(1, len(merged)):5.1f}%)")
    print(f"\n    - Results CSV: {cfg.RESULTS_CSV}")


if __name__ == "__main__":
    main()
