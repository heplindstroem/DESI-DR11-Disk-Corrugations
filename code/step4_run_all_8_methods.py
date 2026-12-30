import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter, binary_dilation
from scipy.signal import find_peaks
import pipeline_config as cfg

ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")
PREPROC_CSV = os.path.join(cfg.WORK_DIR, "sga_preprocessed_master.csv")
FROZEN_CFG_JSON = os.path.join(cfg.WORK_DIR, "pipeline_frozen_v2.json")

FROZEN_PARAMS = {
    "version": "v2.0_frozen_20261217",
    "r_in_uniform_frac": 0.36,
    "r_in_nonbpx_aux_frac": 0.15,
    "r_out_frac": 0.80,
    "zh_band_px": 8,
    "sky_floor_sigma": 1.5,
    "pre_smooth_sigma_px": 1.2,
    "psf_trace_sigma_px": 1.5,
    "macro_sigma_min_px": 1.8,
    "macro_sigma_r25_frac": 0.025,
    "min_peak_dist_min_px": 5,
    "min_peak_dist_r25_frac": 0.06,
    "edge_mask_buf_min_px": 4,
    "edge_mask_buf_r25_frac": 0.03,
    "peak_prominence_px": 0.14,
    "min_coherent_crests": 3,
    "amp_extrema_percentile": 85.0,
    "null_trace_percentile": 95.0,
    "mc_realizations": 500,
    "mad_sigma_mult": 3.0,
    "snr_z_min": 10.0,
    "amp_err_snr_min": 2.0,
}


def nan_gaussian(img, sigma=1.5):
    """NaN-safe 2D Gaussian filter."""
    mask = np.isnan(img)
    if not np.any(mask):
        return gaussian_filter(img, sigma=sigma)
    filled = np.where(mask, 0.0, img)
    weights = np.where(mask, 0.0, 1.0)
    sw = gaussian_filter(weights, sigma=sigma)
    return np.where(sw > 0.1, gaussian_filter(filled, sigma=sigma) / np.maximum(sw, 1e-8), np.nan)
def _trace_half_disk(smooth_data, model_2d, side_sign, r_in, r_out, r25_px, zh, sky_floor):
    """
    Traces, detrends, and detects validated alternating extrema on one half-disk
    (side_sign = -1 for East/left x <= -r_in, +1 for West/right x >= +r_in),
    strictly excluding extrema near inner/outer edges or dilated NaN star masks.
    """
    ny, nx = smooth_data.shape
    my, mx = ny // 2, nx // 2
    zc = np.arange(-zh, zh + 1, dtype=float)

    min_dx = max(3, int(round(r_in)))
    max_dx = min(int(round(r_out)), mx - 3)
    if max_dx - min_dx < 10:
        return np.array([]), np.array([]), np.array([], dtype=bool), np.array([], dtype=int), np.array([], dtype=int), []

    if side_sign < 0:
        dx_grid = np.arange(-max_dx, -min_dx + 1, dtype=int)
    else:
        dx_grid = np.arange(min_dx, max_dx + 1, dtype=int)

    n_cols = len(dx_grid)
    z0_raw = np.full(n_cols, np.nan, dtype=float)
    bad_col = np.zeros(n_cols, dtype=bool)

    for idx, dx in enumerate(dx_grid):
        col_x = mx + int(dx)
        img_col = smooth_data[my - zh:my + zh + 1, col_x]
        nan_frac = float(np.mean(np.isnan(img_col)))
        if nan_frac > 0.30:
            bad_col[idx] = True
            continue
        img_pos = np.clip(np.nan_to_num(img_col, nan=0.0) - sky_floor, 0.0, None)
        tot_img = float(np.sum(img_pos))
        if tot_img <= 0.0:
            bad_col[idx] = True
            continue
        z_data = float(np.sum(zc * img_pos) / tot_img)

        mod_col = model_2d[my - zh:my + zh + 1, col_x]
        mod_pos = np.clip(np.nan_to_num(mod_col, nan=0.0) - sky_floor, 0.0, None)
        tot_mod = float(np.sum(mod_pos))
        z_model = float(np.sum(zc * mod_pos) / tot_mod) if tot_mod > 0.0 else 0.0
        z0_raw[idx] = z_data - z_model

    valid_mask = np.isfinite(z0_raw) & (~bad_col)
    if int(np.sum(valid_mask)) < 10:
        return np.array([]), np.array([]), np.array([], dtype=bool), np.array([], dtype=int), np.array([], dtype=int), []

    # Linearly interpolate short internal NaN gaps strictly for continuous filtering
    idx_all = np.arange(n_cols, dtype=float)
    z0_interp = np.interp(idx_all, idx_all[valid_mask], z0_raw[valid_mask])

    # Dilate masked star/companion columns AND pad inner/outer disk boundaries
    edge_buf = max(FROZEN_PARAMS["edge_mask_buf_min_px"], int(round(FROZEN_PARAMS["edge_mask_buf_r25_frac"] * r25_px)))
    excl = binary_dilation(~valid_mask, iterations=edge_buf)
    excl[:edge_buf] = True
    excl[-edge_buf:] = True

    r_half = dx_grid.astype(float)
    smooth_sig = max(FROZEN_PARAMS["macro_sigma_min_px"], FROZEN_PARAMS["macro_sigma_r25_frac"] * r25_px)
    min_pk_dist = max(FROZEN_PARAMS["min_peak_dist_min_px"], int(round(FROZEN_PARAMS["min_peak_dist_r25_frac"] * r25_px)))

    # Stage B: PSF-scale trace (sigma=1.5 px), linear detrend fitted on unmasked columns
    z0_psf = gaussian_filter(z0_interp, sigma=FROZEN_PARAMS["psf_trace_sigma_px"])
    fit_mask = ~excl if np.sum(~excl) >= 6 else valid_mask
    s_p, i_p = np.polyfit(r_half[fit_mask], z0_psf[fit_mask], 1)
    z0_psf_det = z0_psf - (s_p * r_half + i_p)

    # Stage A: Scale-invariant macro-filter strictly for clean mode localization
    z0_macro = gaussian_filter(z0_interp, sigma=smooth_sig)
    s_m, i_m = np.polyfit(r_half[fit_mask], z0_macro[fit_mask], 1)
    z0_macro_det = z0_macro - (s_m * r_half + i_m)

    prom = FROZEN_PARAMS["peak_prominence_px"]
    pks_raw, _ = find_peaks(z0_macro_det, prominence=prom, distance=min_pk_dist)
    trs_raw, _ = find_peaks(-z0_macro_det, prominence=prom, distance=min_pk_dist)

    pks = np.array([p for p in pks_raw if not excl[p]], dtype=int)
    trs = np.array([t for t in trs_raw if not excl[t]], dtype=int)

    spacings = []
    if len(pks) >= 2:
        spacings.extend(np.diff(r_half[pks]).tolist())
    if len(trs) >= 2:
        spacings.extend(np.diff(r_half[trs]).tolist())

    return r_half, z0_psf_det, excl, pks, trs, spacings


def trace_vertical_wave(data_2d, model_2d, r_in, r_out, r25_px=None, zh_band=8, sky_std=None):
    """
    Two-stage matched-scale wave decomposition evaluated independently on each
    half-disk (left x <= -r_in and right x >= +r_in) with strict mask/edge buffers.
    """
    ny0, nx0 = data_2d.shape
    my0, _ = ny0 // 2, nx0 // 2
    zh = min(zh_band, my0 - 2)
    if sky_std is None:
        finite_pix = data_2d[np.isfinite(data_2d)]
        if finite_pix.size == 0:
            return np.array([]), np.array([]), 0.0, 0, np.nan
        _, _, sky_std = sigma_clipped_stats(finite_pix, sigma=3.0, maxiters=5)
    pad = zh + 4
    y0, y1 = max(0, my0 - pad), min(ny0, my0 + pad + 1)
    smooth_data = nan_gaussian(data_2d[y0:y1, :], sigma=FROZEN_PARAMS["pre_smooth_sigma_px"])
    model_2d = model_2d[y0:y1, :]
    ny, nx = smooth_data.shape
    my, _ = ny // 2, nx // 2
    sky_floor = FROZEN_PARAMS["sky_floor_sigma"] * max(float(sky_std), 1e-7)

    if r25_px is None:
        r25_px = max(20.0, float(r_out) / FROZEN_PARAMS["r_out_frac"])

    r_l, z_l, ex_l, pks_l, trs_l, sp_l = _trace_half_disk(
        smooth_data, model_2d, -1, r_in, r_out, r25_px, zh, sky_floor
    )
    r_r, z_r, ex_r, pks_r, trs_r, sp_r = _trace_half_disk(
        smooth_data, model_2d, +1, r_in, r_out, r25_px, zh, sky_floor
    )

    parts_r, parts_z, parts_ex = [], [], []
    extrema_vals = []
    if len(r_l) > 0:
        parts_r.append(r_l)
        parts_z.append(z_l)
        parts_ex.append(ex_l)
        idx_l = np.concatenate([pks_l, trs_l]) if (len(pks_l) + len(trs_l)) > 0 else np.array([], dtype=int)
        if len(idx_l) > 0:
            extrema_vals.extend(np.abs(z_l[idx_l]).tolist())
    if len(r_r) > 0:
        parts_r.append(r_r)
        parts_z.append(z_r)
        parts_ex.append(ex_r)
        idx_r = np.concatenate([pks_r, trs_r]) if (len(pks_r) + len(trs_r)) > 0 else np.array([], dtype=int)
        if len(idx_r) > 0:
            extrema_vals.extend(np.abs(z_r[idx_r]).tolist())

    if not parts_r:
        return np.array([]), np.array([]), 0.0, 0, np.nan

    r_arr = np.concatenate(parts_r)
    z0_psf_detrend = np.concatenate(parts_z)
    excl_all = np.concatenate(parts_ex)
    crests = int(len(pks_l) + len(trs_l) + len(pks_r) + len(trs_r))

    if crests >= FROZEN_PARAMS["min_coherent_crests"] and len(extrema_vals) >= 3:
        amp_px = float(np.percentile(extrema_vals, FROZEN_PARAMS["amp_extrema_percentile"]))
    else:
        unmasked = ~excl_all
        ref_z = np.abs(z0_psf_detrend[unmasked]) if np.any(unmasked) else np.abs(z0_psf_detrend)
        amp_px = float(np.percentile(ref_z, FROZEN_PARAMS["null_trace_percentile"])) if len(ref_z) > 0 else 0.0

    spacings = sp_l + sp_r
    dom_wl_px = float(np.median(spacings)) if len(spacings) > 0 else np.nan

    return r_arr, z0_psf_detrend, round(amp_px, 4), crests, dom_wl_px
def evaluate_galaxy_8methods(row_dict):
    """Runs M7-led Tractor wave pipeline + supporting M1-M5/M8 diagnostics + Z_IVAR Monte Carlo."""
    sid = str(int(row_dict["01_SGA_ID"]))
    cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
    if not os.path.exists(cube_path):
        return None

    pixscale = float(row_dict.get("Pixscale_Used", cfg.NATIVE_PIXSCALE))
    kpc_arcsec = float(row_dict["kpc_per_arcsec"])
    d25 = float(row_dict["09_D25_LEDA"])
    r25_px = (0.5 * d25 * 60.0) / pixscale
    bpx_class = str(row_dict.get("BPX_Class", "Other"))

    # Primary uniform outer-disk aperture for ALL galaxies (eliminates BPX aperture bias)
    r_in = FROZEN_PARAMS["r_in_uniform_frac"] * r25_px
    r_out = FROZEN_PARAMS["r_out_frac"] * r25_px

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

        # M7: Primary Uniform-Aperture Tractor 2D Residual Vertical Wave Trace
        r_z, z0_z, amp_z_px, crests_z, wl_z_px = trace_vertical_wave(
            z_img, z_mod, r_in, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"]
        )

        # Auxiliary non-BPX inner aperture check (Rin = 0.15 R25) for sensitivity comparison
        if bpx_class not in ("Box", "Peanut", "X-shaped"):
            _, _, amp_015_px, crests_015, _ = trace_vertical_wave(
                z_img, z_mod, FROZEN_PARAMS["r_in_nonbpx_aux_frac"] * r25_px, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"]
            )
        else:
            amp_015_px, crests_015 = amp_z_px, crests_z

        # M8: Multi-Band Tractor Geometric Tension (g_img vs z_img vertical wave trace)
        r_g, z0_g, amp_g_px, _, _ = trace_vertical_wave(
            g_img, g_mod, r_in, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"]
        )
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
            for _ in range(FROZEN_PARAMS["mc_realizations"]):
                z_pert = z_img + rng.normal(0.0, pix_sigma)
                _, _, a_mc, _, wl_mc = trace_vertical_wave(
                    z_pert, z_mod, r_in, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"], sky_std=z_sky
                )
                mc_amps.append(a_mc)
                if np.isfinite(wl_mc):
                    mc_wls.append(wl_mc)

        amp_err_px = float(np.std(mc_amps)) if len(mc_amps) >= 5 else 0.05
        smooth_sig = max(FROZEN_PARAMS["macro_sigma_min_px"], FROZEN_PARAMS["macro_sigma_r25_frac"] * r25_px)
        loc_floor_px = float(np.sqrt(2.0) * smooth_sig)
        if len(mc_wls) >= 5:
            wl_med = float(np.median(mc_wls))
            wl_mc_mad = 1.4826 * float(np.median(np.abs(np.array(mc_wls) - wl_med)))
            wl_err_px = float(np.hypot(wl_mc_mad, loc_floor_px))
        elif np.isfinite(wl_z_px):
            wl_err_px = loc_floor_px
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
        else np.nan
    )

    baseline_px = max(1.0, r_out - r_in)
    is_warp_like = bool(np.isfinite(wl_z_px) and (wl_z_px > baseline_px))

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
        "M7_Wavelength_px": round(wl_z_px, 2) if np.isfinite(wl_z_px) else np.nan,
        "M7_Wavelength_kpc": round(wl_z_kpc, 3) if np.isfinite(wl_z_kpc) else np.nan,
        "M7_WL_Err_kpc": round(wl_err_kpc, 3) if np.isfinite(wl_err_kpc) else np.nan,
        "M7_Is_Warp_Like": is_warp_like,
        "M7_Amp_Rin015_px": round(amp_015_px, 4),
        "M7_Crests_Rin015": crests_015,
        "M8_Tractor_gz_Tension": round(np.nan_to_num(m8_val, nan=0.0), 4),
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


def main(test_limit=None):
    print("==================================================================")
    print("   STAGE 4 (v2.0): TWO-STAGE WAVE EXTRACTION & CALIBRATION        ")
    print("==================================================================\n")

    if not os.path.exists(PREPROC_CSV):
        print(f"Missing {PREPROC_CSV}. Run step3_preprocess_cube.py first.")
        return

    df = pd.read_csv(PREPROC_CSV)
    if test_limit is not None:
        df = df.head(int(test_limit)).copy()
    tasks = [row.to_dict() for _, row in df.iterrows()]
    n_workers = max(1, cpu_count() - 2)
    print(f"Evaluating M7-led pipeline + IVAR Monte Carlo across {len(tasks)} cubes ({n_workers} cores)...")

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

    qc_clean_mask = (merged["Step3_QC_Flag"] == "OK") & (merged["Disk_SNR_z"] >= FROZEN_PARAMS["snr_z_min"])
    cal_df = merged[qc_clean_mask] if qc_clean_mask.sum() >= 20 else merged

    med_m7, sig_m7, thr_m7 = mad_threshold(cal_df["M7_Tractor_Amp_px"], sigma_mult=FROZEN_PARAMS["mad_sigma_mult"])
    med_m8, sig_m8, thr_m8 = mad_threshold(cal_df["M8_Tractor_gz_Tension"], sigma_mult=FROZEN_PARAMS["mad_sigma_mult"])
    med_m2, sig_m2, thr_m2 = mad_threshold(cal_df["M2_z_fourier_m1"], sigma_mult=FROZEN_PARAMS["mad_sigma_mult"])

    merged["M7_Thresh_3MAD_px"] = round(thr_m7, 4)
    merged["M8_Thresh_3MAD_px"] = round(thr_m8, 4)
    merged["M2_Thresh_3MAD"] = round(thr_m2, 4)
    merged["M7_Det_SNR"] = np.round(merged["M7_Tractor_Amp_px"] / max(sig_m7, 1e-4), 2)
    merged["M7_Wave_SNR"] = merged["M7_Det_SNR"]

    m7_sig = (merged["M7_Tractor_Amp_px"] >= thr_m7) & (merged["M7_Coherent_Crests"] >= FROZEN_PARAMS["min_coherent_crests"])
    m8_sig = merged["M8_Tractor_gz_Tension"] >= thr_m8
    m2_sig = merged["M2_z_fourier_m1"] >= thr_m2
    is_clean = (merged["Step3_QC_Flag"] == "OK") & (merged["Disk_SNR_z"] >= FROZEN_PARAMS["snr_z_min"])
    amp_snr_ok = merged["M7_Tractor_Amp_kpc"] >= FROZEN_PARAMS["amp_err_snr_min"] * merged["M7_Amp_Err_kpc"]
    not_warp = ~merged["M7_Is_Warp_Like"].astype(bool)

    grades = []
    for idx in range(len(merged)):
        if m7_sig.iloc[idx] and is_clean.iloc[idx] and not_warp.iloc[idx] and amp_snr_ok.iloc[idx] and (m8_sig.iloc[idx] or m2_sig.iloc[idx]):
            grades.append("Grade_A")
        elif m7_sig.iloc[idx] and is_clean.iloc[idx] and not_warp.iloc[idx]:
            grades.append("Grade_B")
        elif m7_sig.iloc[idx] and is_clean.iloc[idx] and (not not_warp.iloc[idx]):
            grades.append("Warp_LongMode")
        elif m7_sig.iloc[idx]:
            grades.append("Grade_C")
        else:
            grades.append("Null")

    merged["Wave_Grade"] = grades
    grade_order = {"Grade_A": 0, "Grade_B": 1, "Warp_LongMode": 2, "Grade_C": 3, "Null": 4}
    merged["_g_rank"] = merged["Wave_Grade"].map(grade_order)
    merged = merged.sort_values(by=["_g_rank", "M7_Tractor_Amp_px"], ascending=[True, False]).drop(columns=["_g_rank"])

    if test_limit is None:
        merged.to_csv(cfg.RESULTS_CSV, index=False)
        frozen_record = dict(FROZEN_PARAMS)
        frozen_record["calibrated_thresholds"] = {
            "M7_median_px": round(med_m7, 4),
            "M7_sigma_MAD_px": round(sig_m7, 4),
            "M7_3sigma_MAD_px": round(thr_m7, 4),
            "M8_median_px": round(med_m8, 4),
            "M8_sigma_MAD_px": round(sig_m8, 4),
            "M8_3sigma_MAD_px": round(thr_m8, 4),
            "M2_median": round(med_m2, 4),
            "M2_sigma_MAD": round(sig_m2, 4),
            "M2_3sigma_MAD": round(thr_m2, 4),
        }
        with open(FROZEN_CFG_JSON, "w", encoding="utf-8") as jf:
            json.dump(frozen_record, jf, indent=2)

    print(f"\n>>> Stage 4 Complete! Evaluated {len(merged)} galaxies.")
    print(f"    - M7 Tractor Zero-Point : Median={med_m7:.4f} px | sigma_MAD={sig_m7:.4f} px | 3*sigma_MAD={thr_m7:.4f} px")
    print(f"    - M8 Multi-Band Tension : Median={med_m8:.4f} px | sigma_MAD={sig_m8:.4f} px | 3*sigma_MAD={thr_m8:.4f} px")
    print(f"    - M2 Azimuthal m=1      : Median={med_m2:.4f}    | sigma_MAD={sig_m2:.4f}    | 3*sigma_MAD={thr_m2:.4f}")
    print("\n    Grade Breakdown:")
    for g in ["Grade_A", "Grade_B", "Warp_LongMode", "Grade_C", "Null"]:
        cnt = int((merged["Wave_Grade"] == g).sum())
        print(f"      - {g:<14} : {cnt:>4} ({100.0 * cnt / max(1, len(merged)):5.1f}%)")
    if test_limit is None:
        print(f"\n    - Results CSV  : {cfg.RESULTS_CSV}")
        print(f"    - Frozen Config: {FROZEN_CFG_JSON}")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(test_limit=lim)
