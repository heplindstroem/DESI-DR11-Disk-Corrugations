import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter, binary_dilation
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
import pipeline_config as cfg

ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")
PREPROC_CSV = os.path.join(cfg.WORK_DIR, "sga_preprocessed_master.csv")
V1_RESULTS_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalog"))

FROZEN_CFG_JSON = os.path.join(cfg.WORK_DIR, "pipeline_frozen_v21.json")
EXTREMUM_AUDIT_CSV = os.path.join(cfg.WORK_DIR, "extremum_audit_table.csv")
V1_GRADEA_AUDIT_CSV = os.path.join(cfg.WORK_DIR, "V1_GradeA_audit.csv")

FROZEN_PARAMS = {
    "version": "v2.1_frozen_20261217",
    "r_in_primary_frac": 0.36,
    "r_in_sensitivity_fracs": [0.15, 0.25, 0.30, 0.36, 0.40],
    "r_out_frac": 0.80,
    "zh_band_px": 8,
    "sky_floor_sigma": 1.5,
    "pre_smooth_sigma_px": 1.2,
    "psf_trace_sigma_px": 1.5,
    "psf_fwhm_arcsec": 1.05,
    "macro_sigma_min_px": 1.8,
    "macro_sigma_r25_frac": 0.025,
    "min_peak_dist_min_px": 5,
    "min_peak_dist_r25_frac": 0.06,
    "edge_mask_buf_min_px": 4,
    "edge_mask_buf_r25_frac": 0.03,
    "seed_prominence_px": 0.10,
    "prom_local_sigma_mult": 3.0,
    "prom_amp_frac": 0.25,
    "min_counted_extrema": 3,
    "min_same_sign_intervals_for_wl": 2,
    "baseline_cycles_divisor": 1.5,
    "amp_extrema_percentile": 85.0,
    "null_trace_percentile": 95.0,
    "mc_realizations": 250,
    "sys_floor_amp_kpc": 0.015,
    "sys_floor_wl_kpc": 0.15,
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
def _trace_half_disk(smooth_data, model_2d, side_sign, r_in, r_out, r25_px, zh, sky_floor,
                     prom_override=None, return_extrema_records=False, gal_meta=None):
    """
    Traces, linearly detrends, and extracts individually significant extrema on one
    half-disk (side_sign = -1 for East/left x <= -r_in, +1 for West/right x >= +r_in),
    strictly enforcing mask/edge exclusion buffers and MC4 prominence floor.
    """
    ny, nx = smooth_data.shape
    my, mx = ny // 2, nx // 2
    zc = np.arange(-zh, zh + 1, dtype=float)

    min_dx = max(3, int(round(r_in)))
    max_dx = min(int(round(r_out)), mx - 3)
    if max_dx - min_dx < 10:
        return np.array([]), np.array([]), np.array([], dtype=bool), np.array([], dtype=int), np.array([], dtype=int), [], 0.0, []

    dx_grid = np.arange(-max_dx, -min_dx + 1, dtype=int) if side_sign < 0 else np.arange(min_dx, max_dx + 1, dtype=int)
    n_cols = len(dx_grid)
    z0_raw = np.full(n_cols, np.nan, dtype=float)
    bad_col = np.zeros(n_cols, dtype=bool)

    for idx, dx in enumerate(dx_grid):
        col_x = mx + int(dx)
        img_col = smooth_data[my - zh:my + zh + 1, col_x]
        if float(np.mean(np.isnan(img_col))) > 0.30:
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
        return np.array([]), np.array([]), np.array([], dtype=bool), np.array([], dtype=int), np.array([], dtype=int), [], 0.0, []

    idx_all = np.arange(n_cols, dtype=float)
    z0_interp = np.interp(idx_all, idx_all[valid_mask], z0_raw[valid_mask])

    edge_buf = max(FROZEN_PARAMS["edge_mask_buf_min_px"], int(round(FROZEN_PARAMS["edge_mask_buf_r25_frac"] * r25_px)))
    mask_dil = binary_dilation(~valid_mask, iterations=edge_buf)
    excl = mask_dil.copy()
    excl[:edge_buf] = True
    excl[-edge_buf:] = True

    l_meas_px = float(np.sum(~excl))
    r_half = dx_grid.astype(float)
    smooth_sig = max(FROZEN_PARAMS["macro_sigma_min_px"], FROZEN_PARAMS["macro_sigma_r25_frac"] * r25_px)
    min_pk_dist = max(FROZEN_PARAMS["min_peak_dist_min_px"], int(round(FROZEN_PARAMS["min_peak_dist_r25_frac"] * r25_px)))

    z0_psf = gaussian_filter(z0_interp, sigma=FROZEN_PARAMS["psf_trace_sigma_px"])
    fit_mask = ~excl if np.sum(~excl) >= 6 else valid_mask
    s_p, i_p = np.polyfit(r_half[fit_mask], z0_psf[fit_mask], 1)
    z0_psf_det = z0_psf - (s_p * r_half + i_p)

    diffs = np.diff(z0_psf_det[fit_mask]) if np.sum(fit_mask) >= 5 else np.diff(z0_psf_det)
    sigma_local = max(0.02, float(1.4826 * np.median(np.abs(diffs)) / np.sqrt(2.0)) * np.sqrt(smooth_sig / 1.5))

    z0_macro = gaussian_filter(z0_interp, sigma=smooth_sig)
    s_m, i_m = np.polyfit(r_half[fit_mask], z0_macro[fit_mask], 1)
    z0_macro_det = z0_macro - (s_m * r_half + i_m)

    seed_prom = FROZEN_PARAMS["seed_prominence_px"] if prom_override is None else float(prom_override)
    pks_seed, pk_props = find_peaks(z0_macro_det, prominence=seed_prom, distance=min_pk_dist)
    trs_seed, tr_props = find_peaks(-z0_macro_det, prominence=seed_prom, distance=min_pk_dist)

    in_pks = [p for p in pks_seed if not excl[p]]
    in_trs = [t for t in trs_seed if not excl[t]]
    in_all = in_pks + in_trs
    a_seed = float(np.percentile(np.abs(z0_psf_det[in_all]), 85.0)) if len(in_all) > 0 else 0.0
    prom_floor = max(FROZEN_PARAMS["prom_local_sigma_mult"] * sigma_local, FROZEN_PARAMS["prom_amp_frac"] * a_seed) if prom_override is None else float(prom_override)

    pks_ok, trs_ok = [], []
    records = []
    bad_indices = np.where(~valid_mask)[0]

    for sign_label, idx_arr, props in [("+", pks_seed, pk_props), ("-", trs_seed, tr_props)]:
        proms = props["prominences"]
        for k_i, col_i in enumerate(idx_arr):
            prom_val = float(proms[k_i])
            dist_mask_px = float(np.min(np.abs(bad_indices - col_i))) if len(bad_indices) > 0 else float(n_cols)
            dist_edge_px = float(min(col_i, (n_cols - 1) - col_i))
            in_ap = bool(not excl[col_i])
            local_sn = float(abs(z0_psf_det[col_i]) / max(sigma_local, 1e-4))

            if not in_ap:
                reason = "mask_adjacent" if mask_dil[col_i] else "edge_buffer"
                counted = False
            elif prom_val < prom_floor:
                reason = "low_prominence_or_SN"
                counted = False
            else:
                reason = "counted"
                counted = True
                if sign_label == "+":
                    pks_ok.append(int(col_i))
                else:
                    trs_ok.append(int(col_i))

            if return_extrema_records and gal_meta is not None:
                px_to_kpc = gal_meta["pixscale"] * gal_meta["kpc_arcsec"]
                records.append({
                    "01_SGA_ID": gal_meta["sga_id"],
                    "03_GALAXY": gal_meta["gal_name"],
                    "Side": "East_Neg" if side_sign < 0 else "West_Pos",
                    "x_px": round(float(r_half[col_i]), 2),
                    "x_kpc": round(float(r_half[col_i] * px_to_kpc), 3),
                    "x_over_R25": round(float(r_half[col_i] / max(r25_px, 1.0)), 3),
                    "z0_px": round(float(z0_psf_det[col_i]), 4),
                    "z0_kpc": round(float(z0_psf_det[col_i] * px_to_kpc), 4),
                    "Sign": sign_label,
                    "Prominence_px": round(prom_val, 4),
                    "Prom_Floor_px": round(prom_floor, 4),
                    "Local_Sigma_px": round(sigma_local, 4),
                    "Local_SN": round(local_sn, 2),
                    "Dist_to_Mask_px": round(dist_mask_px, 1),
                    "Dist_to_Edge_px": round(dist_edge_px, 1),
                    "Inside_Aperture": in_ap,
                    "Counted_Flag": counted,
                    "Exclusion_Reason": reason,
                })

    pks = np.array(pks_ok, dtype=int)
    trs = np.array(trs_ok, dtype=int)
    spacings = []
    if len(pks) >= 2:
        spacings.extend(np.diff(r_half[pks]).tolist())
    if len(trs) >= 2:
        spacings.extend(np.diff(r_half[trs]).tolist())

    return r_half, z0_psf_det, excl, pks, trs, spacings, l_meas_px, records
def _fit_sinusoid_amplitude(r_arr, z0_arr, excl_arr, wl_init_px, amp_init_px):
    """Fits A * sin(2*pi*x/lambda + phi) + c on unmasked columns for secondary A_z,fit column."""
    ok = ~excl_arr
    if int(np.sum(ok)) < 12 or not np.isfinite(wl_init_px) or wl_init_px <= 4.0 or amp_init_px <= 0.0:
        return np.nan
    x = r_arr[ok]
    y = z0_arr[ok]

    def model(xv, amp, wl, phi, c0):
        return amp * np.sin(2.0 * np.pi * xv / wl + phi) + c0

    try:
        p0 = [amp_init_px, wl_init_px, 0.0, 0.0]
        bounds = ([0.0, 4.0, -2.0 * np.pi, -2.0], [10.0, max(20.0, 2.5 * np.ptp(x)), 2.0 * np.pi, 2.0])
        popt, _ = curve_fit(model, x, y, p0=p0, bounds=bounds, maxfev=800)
        return float(abs(popt[0]))
    except Exception:
        return np.nan


def compute_bpx_metrics(z_img, r25_px):
    """Extracts continuous BPX_Shoulder_Ratio and splits 'Other' into No_Bulge / Classical_Bulge / Uncertain_Asym."""
    smooth = nan_gaussian(z_img, sigma=1.2)
    _, _, sky_std = sigma_clipped_stats(np.nan_to_num(smooth, nan=0.0), sigma=3.0, maxiters=5)
    sky_std = max(float(sky_std), 1e-5)
    ny, nx = smooth.shape
    my, mx = ny // 2, nx // 2
    rb0 = max(3, int(0.12 * r25_px))
    rb1 = max(rb0 + 4, int(0.36 * r25_px))
    zh_in = max(8, int(0.18 * r25_px))
    log_sb = np.log10(np.clip(smooth / sky_std, 1.0, None))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        l_sl = np.nanmean(log_sb[my - zh_in:my + zh_in + 1, mx - rb1:mx - rb0], axis=1)
        r_sl = np.nanmean(log_sb[my - zh_in:my + zh_in + 1, mx + rb0:mx + rb1], axis=1)
        v_prof = np.nan_to_num(np.nanmean(np.vstack([l_sl, r_sl]), axis=0), nan=0.0)
        tl = log_sb[my + 1:my + zh_in + 1, mx - rb1:mx - rb0]
        bl = log_sb[my - zh_in:my, mx - rb1:mx - rb0][::-1, :]
        tr = log_sb[my + 1:my + zh_in + 1, mx + rb0:mx + rb1][:, ::-1]
        br = log_sb[my - zh_in:my, mx + rb0:mx + rb1][::-1, ::-1]
        h = min(tl.shape[0], bl.shape[0], tr.shape[0], br.shape[0])
        w = min(tl.shape[1], bl.shape[1], tr.shape[1], br.shape[1])
        if h > 2 and w > 2:
            quad = np.nanmean(np.stack([tl[:h, :w], bl[:h, :w], tr[:h, :w], br[:h, :w]]), axis=0)
            q_asym = float(np.nanstd(tl[:h, :w] - quad) / (np.nanmean(quad) + 1e-8))
        else:
            q_asym = 1.0
        z_idx = np.abs(np.arange(len(v_prof)) - zh_in)
        z_lo, z_hi = max(4, int(0.08 * r25_px)), max(6, int(0.16 * r25_px))
        sh_mask = (z_idx >= z_lo) & (z_idx <= min(z_hi, zh_in))
        sh_rat = float(np.nanmean(v_prof[sh_mask]) / (np.nanmax(v_prof) + 1e-8)) if np.any(sh_mask) else 0.0

        r_core = max(2, int(0.15 * r25_px))
        r_disk = max(r_core + 4, int(0.55 * r25_px))
        core_sb = float(np.nanmean(smooth[my - 3:my + 4, mx - r_core:mx + r_core + 1]))
        disk_sb = max(sky_std, float(np.nanmean(smooth[my - 3:my + 4, mx + rb1:mx + r_disk])))
        bulge_conc = core_sb / disk_sb

    if q_asym >= 0.32:
        sub_other = "Uncertain_Asym"
    elif bulge_conc >= 3.5:
        sub_other = "Classical_Bulge"
    else:
        sub_other = "No_Bulge"
    return round(sh_rat, 4), round(q_asym, 4), round(bulge_conc, 2), sub_other


def trace_vertical_wave(data_2d, model_2d, r_in, r_out, r25_px=None, zh_band=8, sky_std=None,
                        prom_override=None, return_extrema_records=False, gal_meta=None):
    """
    Two-stage matched-scale wave decomposition evaluated independently on each
    half-disk with MC4 prominence floor, mask/edge buffers, and secondary amplitude metrics.
    """
    ny0, nx0 = data_2d.shape
    my0, _ = ny0 // 2, nx0 // 2
    zh = min(zh_band, my0 - 2)
    if sky_std is None:
        finite_pix = data_2d[np.isfinite(data_2d)]
        if finite_pix.size == 0:
            return np.array([]), np.array([]), 0.0, 0, np.nan, 0.0, 0.0, 0, 0.0, []
        _, _, sky_std = sigma_clipped_stats(finite_pix, sigma=3.0, maxiters=5)
    sky_floor = FROZEN_PARAMS["sky_floor_sigma"] * max(float(sky_std), 1e-7)

    pad = zh + 4
    y0, y1 = max(0, my0 - pad), min(ny0, my0 + pad + 1)
    smooth_data = nan_gaussian(data_2d[y0:y1, :], sigma=FROZEN_PARAMS["pre_smooth_sigma_px"])
    model_crop = model_2d[y0:y1, :]

    if r25_px is None:
        r25_px = max(20.0, float(r_out) / FROZEN_PARAMS["r_out_frac"])

    r_l, z_l, ex_l, pks_l, trs_l, sp_l, l_meas_l, rec_l = _trace_half_disk(
        smooth_data, model_crop, -1, r_in, r_out, r25_px, zh, sky_floor,
        prom_override=prom_override, return_extrema_records=return_extrema_records, gal_meta=gal_meta
    )
    r_r, z_r, ex_r, pks_r, trs_r, sp_r, l_meas_r, rec_r = _trace_half_disk(
        smooth_data, model_crop, +1, r_in, r_out, r25_px, zh, sky_floor,
        prom_override=prom_override, return_extrema_records=return_extrema_records, gal_meta=gal_meta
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
        return np.array([]), np.array([]), 0.0, 0, np.nan, 0.0, 0.0, 0, 0.0, []

    r_arr = np.concatenate(parts_r)
    z0_psf_detrend = np.concatenate(parts_z)
    excl_all = np.concatenate(parts_ex)
    unmasked = ~excl_all
    ref_z = np.abs(z0_psf_detrend[unmasked]) if np.any(unmasked) else np.abs(z0_psf_detrend)
    amp_rms_px = float(np.sqrt(np.mean(ref_z ** 2))) if len(ref_z) > 0 else 0.0

    n_extrema = int(len(pks_l) + len(trs_l) + len(pks_r) + len(trs_r))
    if n_extrema >= FROZEN_PARAMS["min_counted_extrema"] and len(extrema_vals) >= 3:
        amp_85_px = float(np.percentile(extrema_vals, FROZEN_PARAMS["amp_extrema_percentile"]))
        amp_max_px = float(np.max(extrema_vals))
    else:
        amp_85_px = float(np.percentile(ref_z, FROZEN_PARAMS["null_trace_percentile"])) if len(ref_z) > 0 else 0.0
        amp_max_px = float(np.max(ref_z)) if len(ref_z) > 0 else 0.0

    spacings = sp_l + sp_r
    n_intervals = len(spacings)
    dom_wl_px = float(np.median(spacings)) if n_intervals > 0 else np.nan
    l_meas_px = float(l_meas_l + l_meas_r)

    all_recs = rec_l + rec_r
    all_recs.sort(key=lambda d: d["x_px"])
    cnt_idx = 0
    for rec in all_recs:
        if rec["Counted_Flag"]:
            cnt_idx += 1
            rec["Counted_Index"] = cnt_idx
        else:
            rec["Counted_Index"] = 0

    return r_arr, z0_psf_detrend, round(amp_85_px, 4), n_extrema, dom_wl_px, round(amp_max_px, 4), round(amp_rms_px, 4), n_intervals, l_meas_px, all_recs
def evaluate_galaxy_v21(row_dict):
    """Runs frozen v2.1 pipeline: common aperture, sensitivity apertures, full error budget, and audit exports."""
    sid = str(int(row_dict["01_SGA_ID"]))
    gal_name = str(row_dict.get("03_GALAXY", f"SGA_{sid}"))
    cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
    if not os.path.exists(cube_path):
        return None
    pixscale = float(row_dict.get("Pixscale_Used", cfg.NATIVE_PIXSCALE))
    kpc_arcsec = float(row_dict["kpc_per_arcsec"])
    px_to_kpc = pixscale * kpc_arcsec
    d25 = float(row_dict["09_D25_LEDA"])
    r25_px = (0.5 * d25 * 60.0) / pixscale
    bpx_class = str(row_dict.get("BPX_Class", "Other"))
    r_in = FROZEN_PARAMS["r_in_primary_frac"] * r25_px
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
    sh_rat, q_asym, bulge_conc, other_subgroup = compute_bpx_metrics(z_img, r25_px)
    morph_detailed = bpx_class if bpx_class != "Other" else f"Other:{other_subgroup}"
    disk_zone = (dx_map >= r_in) & (dx_map <= r_out) & (dy_map <= max(5, int(0.12 * r25_px)))
    gal_meta = {"sga_id": int(sid), "gal_name": gal_name, "pixscale": pixscale, "kpc_arcsec": kpc_arcsec}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        valid_gr = (g_img > 2.0 * g_sky) & (r_img > 2.0 * z_sky)
        gr_color = np.where(valid_gr, -2.5 * np.log10(np.clip(g_img / np.maximum(r_img, 1e-5), 1e-3, 1e3)), np.nan)
        gr_smooth = nan_gaussian(gr_color, sigma=10.0)
        m1_val = float(np.nanstd((gr_color - gr_smooth)[disk_zone])) if np.any(disk_zone) else 0.0
        left_z = z_img[my - 4:my + 5, max(0, mx - int(r_out)):max(1, mx - int(r_in))]
        right_z = z_img[my - 4:my + 5, min(nx - 1, mx + int(r_in)):min(nx, mx + int(r_out))][:, ::-1]
        w_m2 = min(left_z.shape[1], right_z.shape[1])
        if w_m2 > 4:
            l_p = np.nanmean(left_z[:, :w_m2], axis=0)
            r_p = np.nanmean(right_z[:, :w_m2], axis=0)
            m2_val = float(np.nanmean(np.abs(l_p - r_p) / (np.abs(l_p + r_p) + z_sky)))
        else:
            m2_val = 0.0
        z_smooth = nan_gaussian(z_img, sigma=8.0)
        m3_val = float(np.nanstd((z_img - z_smooth)[disk_zone]) / z_sky) if np.any(disk_zone) else 0.0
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
        valid_gz = (g_img > 2.0 * g_sky) & (z_img > 2.0 * z_sky)
        gz_color = np.where(valid_gz, -2.5 * np.log10(np.clip(g_img / np.maximum(z_img, 1e-5), 1e-3, 1e3)), np.nan)
        gz_up = gz_color[max(0, my + 1):min(ny, my + 5), :]
        gz_lo = gz_color[max(0, my - 4):min(ny, my), :]
        m5_val = float(np.nanstd(np.nanmean(gz_up[:, cols_ok], axis=0) - np.nanmean(gz_lo[:, cols_ok], axis=0))) if np.any(cols_ok) else 0.0
        r_z, z0_z, amp_z_px, n_ext_z, wl_z_px, amp_max_px, amp_rms_px, n_int_z, l_meas_px, ext_recs = trace_vertical_wave(
            z_img, z_mod, r_in, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"],
            sky_std=z_sky, return_extrema_records=True, gal_meta=gal_meta
        )
        amp_fit_px = _fit_sinusoid_amplitude(r_z, z0_z, np.zeros_like(r_z, dtype=bool), wl_z_px, amp_z_px)
        sens_amps, sens_exts = {}, {}
        for f_in in FROZEN_PARAMS["r_in_sensitivity_fracs"]:
            _, _, a_s, n_s, _, _, _, _, _, _ = trace_vertical_wave(
                z_img, z_mod, f_in * r25_px, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"], sky_std=z_sky
            )
            sens_amps[f_in] = a_s
            sens_exts[f_in] = n_s
        _, _, amp_in75_px, n_ext_in75, _, _, _, _, _, _ = trace_vertical_wave(
            z_img, z_mod, r_in, 0.75 * r25_px, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"], sky_std=z_sky
        )
        r_g, z0_g, amp_g_px, _, _, _, _, _, _, _ = trace_vertical_wave(
            g_img, g_mod, r_in, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"], sky_std=g_sky
        )
        if len(r_z) > 5 and len(r_g) == len(r_z):
            m8_val = float(np.std(z0_g - z0_z))
        else:
            m8_val = float(abs(amp_g_px - amp_z_px))
        z_ivar = layers.get("Z_IVAR", None)
        if z_ivar is not None:
            pix_sigma = np.where((z_ivar > 0) & np.isfinite(z_ivar), 1.0 / np.sqrt(np.maximum(z_ivar, 1e-12)), z_sky)
        else:
            pix_sigma = np.full_like(z_img, z_sky)
        rng = np.random.default_rng(int(sid))
        mc_amps, mc_wls = [], []
        if amp_z_px > 0:
            for _ in range(FROZEN_PARAMS["mc_realizations"]):
                sky_jit = float(rng.normal(0.0, 0.25 * z_sky))
                rin_jit = r_in + float(rng.normal(0.0, 0.75))
                z_pert = z_img + rng.normal(0.0, pix_sigma) + sky_jit
                _, _, a_mc, _, wl_mc, _, _, _, _, _ = trace_vertical_wave(
                    z_pert, z_mod, max(3.0, rin_jit), r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"], sky_std=z_sky
                )
                mc_amps.append(a_mc)
                if np.isfinite(wl_mc):
                    mc_wls.append(wl_mc)
        amp_stat_err_px = float(np.std(mc_amps)) if len(mc_amps) >= 5 else 0.05
        smooth_sig = max(FROZEN_PARAMS["macro_sigma_min_px"], FROZEN_PARAMS["macro_sigma_r25_frac"] * r25_px)
        loc_floor_px = float(np.sqrt(2.0) * smooth_sig)
        if len(mc_wls) >= 5:
            wl_med = float(np.median(mc_wls))
            wl_mc_mad = 1.4826 * float(np.median(np.abs(np.array(mc_wls) - wl_med)))
            wl_stat_err_px = float(np.hypot(wl_mc_mad, loc_floor_px))
        elif np.isfinite(wl_z_px):
            wl_stat_err_px = loc_floor_px
        else:
            wl_stat_err_px = np.nan
        dist_mpc = float(row_dict["Dist_Mpc"])
        dist_src = str(row_dict.get("Dist_Source", "LEDA"))
        if "CF4" in dist_src:
            frac_dist_err = 0.08
        else:
            cz_est = max(500.0, dist_mpc * cfg.H0_KMS_MPC)
            frac_dist_err = float(np.hypot(250.0 / cz_est, 0.05))
    amp_z_kpc = amp_z_px * px_to_kpc
    amp_max_kpc = amp_max_px * px_to_kpc
    amp_rms_kpc = amp_rms_px * px_to_kpc
    amp_fit_kpc = amp_fit_px * px_to_kpc if np.isfinite(amp_fit_px) else np.nan
    amp_in75_kpc = amp_in75_px * px_to_kpc
    amp_stat_kpc = amp_stat_err_px * px_to_kpc
    amp_sys_kpc = float(np.hypot(amp_z_kpc * frac_dist_err, FROZEN_PARAMS["sys_floor_amp_kpc"]))
    amp_err_kpc = float(np.hypot(amp_stat_kpc, amp_sys_kpc))
    l_meas_kpc = l_meas_px * px_to_kpc
    psf_res_floor_kpc = 2.0 * FROZEN_PARAMS["psf_fwhm_arcsec"] * kpc_arcsec
    wl_z_kpc = wl_z_px * px_to_kpc if np.isfinite(wl_z_px) else np.nan
    if np.isfinite(wl_z_kpc) and np.isfinite(wl_stat_err_px):
        wl_stat_kpc = wl_stat_err_px * px_to_kpc
        wl_sys_kpc = float(np.hypot(wl_z_kpc * frac_dist_err, FROZEN_PARAMS["sys_floor_wl_kpc"]))
        wl_err_kpc = float(np.hypot(wl_stat_kpc, wl_sys_kpc))
    else:
        wl_stat_kpc = np.nan
        wl_sys_kpc = np.nan
        wl_err_kpc = np.nan
    max_corr_wl_kpc = l_meas_kpc / FROZEN_PARAMS["baseline_cycles_divisor"]
    is_warp_like = bool(np.isfinite(wl_z_kpc) and (wl_z_kpc > max_corr_wl_kpc))
    wl_unconstrained = bool(
        (not np.isfinite(wl_z_kpc))
        or (n_int_z < FROZEN_PARAMS["min_same_sign_intervals_for_wl"])
        or (wl_z_kpc < psf_res_floor_kpc)
        or (np.isfinite(wl_err_kpc) and (wl_err_kpc >= wl_z_kpc))
    )
    counted_abs = sorted([abs(r["z0_kpc"]) for r in ext_recs if r["Counted_Flag"]], reverse=True)
    if len(counted_abs) >= 2 and amp_z_kpc > 0:
        second_amp = float(np.percentile(counted_abs[1:], FROZEN_PARAMS["amp_extrema_percentile"])) if len(counted_abs) >= 4 else counted_abs[1]
        top_ext_dominance = float(max(0.0, (amp_z_kpc - second_amp) / amp_z_kpc))
    else:
        top_ext_dominance = 1.0 if len(counted_abs) == 1 else 0.0
    in75_amp_ratio = float(amp_in75_kpc / amp_z_kpc) if amp_z_kpc > 0 else 0.0
    res = {
        "01_SGA_ID": int(sid),
        "BPX_Shoulder_Ratio": sh_rat,
        "BPX_Quad_Asym": q_asym,
        "Bulge_Concentration": bulge_conc,
        "Other_Bulge_Subgroup": other_subgroup,
        "Morph_Detailed": morph_detailed,
        "M1_gr_unsharp": round(np.nan_to_num(m1_val, nan=0.0), 4),
        "M2_z_fourier_m1": round(np.nan_to_num(m2_val, nan=0.0), 4),
        "M3_exp2d_resid": round(np.nan_to_num(m3_val, nan=0.0), 4),
        "M4_hz_slice_asym": round(np.nan_to_num(m4_val, nan=0.0), 4),
        "M5_gz_color_m1": round(np.nan_to_num(m5_val, nan=0.0), 4),
        "M7_Tractor_Amp_px": round(amp_z_px, 4),
        "M7_Amp_Stat_Err_px": round(amp_stat_err_px, 4),
        "M7_Tractor_Amp_kpc": round(amp_z_kpc, 4),
        "M7_Amp_Stat_Err_kpc": round(amp_stat_kpc, 4),
        "M7_Amp_Sys_Err_kpc": round(amp_sys_kpc, 4),
        "M7_Amp_Err_kpc": round(amp_err_kpc, 4),
        "M7_Amp_Max_kpc": round(amp_max_kpc, 4),
        "M7_Amp_RMS_kpc": round(amp_rms_kpc, 4),
        "M7_Amp_Fit_kpc": round(amp_fit_kpc, 4) if np.isfinite(amp_fit_kpc) else np.nan,
        "M7_N_Extrema": n_ext_z,
        "M7_Same_Sign_Intervals": n_int_z,
        "M7_L_Meas_kpc": round(l_meas_kpc, 3),
        "M7_Wavelength_px": round(wl_z_px, 2) if np.isfinite(wl_z_px) else np.nan,
        "M7_Wavelength_kpc": round(wl_z_kpc, 3) if np.isfinite(wl_z_kpc) else np.nan,
        "M7_WL_Stat_Err_kpc": round(wl_stat_kpc, 3) if np.isfinite(wl_stat_kpc) else np.nan,
        "M7_WL_Sys_Err_kpc": round(wl_sys_kpc, 3) if np.isfinite(wl_sys_kpc) else np.nan,
        "M7_WL_Err_kpc": round(wl_err_kpc, 3) if np.isfinite(wl_err_kpc) else np.nan,
        "M7_WL_Unconstrained": wl_unconstrained,
        "M7_Is_Warp_Like": is_warp_like,
        "M7_Top_Ext_Dominance": round(top_ext_dominance, 3),
        "M7_In75_Amp_Ratio": round(in75_amp_ratio, 3),
        "M7_In75_N_Extrema": n_ext_in75,
        "M7_Amp_Rin015_px": round(sens_amps[0.15], 4),
        "M7_Ext_Rin015": sens_exts[0.15],
        "M7_Amp_Rin025_px": round(sens_amps[0.25], 4),
        "M7_Ext_Rin025": sens_exts[0.25],
        "M7_Amp_Rin030_px": round(sens_amps[0.30], 4),
        "M7_Ext_Rin030": sens_exts[0.30],
        "M7_Amp_Rin040_px": round(sens_amps[0.40], 4),
        "M7_Ext_Rin040": sens_exts[0.40],
        "M8_Tractor_gz_Tension": round(np.nan_to_num(m8_val, nan=0.0), 4),
    }
    return res, ext_recs


def mad_threshold(series, sigma_mult=3.0):
    """Computes Median + sigma_mult * 1.4826 * MAD non-parametric threshold."""
    vals = pd.to_numeric(series, errors="coerce").dropna().values
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma_mad = 1.4826 * mad
    return med, sigma_mad, med + sigma_mult * sigma_mad


def build_v1_gradeA_audit(merged_df):
    """Evaluates all 10 original V1 Grade_A galaxies against Issue 2 pre-registered multi-band/azimuthally confirmed rules."""
    if not os.path.exists(V1_RESULTS_CSV):
        return
    v1 = pd.read_csv(V1_RESULTS_CSV)
    g1 = v1[v1["Wave_Grade"] == "Grade_A"][
        ["01_SGA_ID", "03_GALAXY", "M7_Tractor_Amp_kpc", "M7_Coherent_Crests", "M7_Wavelength_kpc"]
    ].rename(columns={
        "M7_Tractor_Amp_kpc": "V1_Az_kpc",
        "M7_Coherent_Crests": "V1_N_Crests",
        "M7_Wavelength_kpc": "V1_WL_kpc",
    })
    aud = pd.merge(g1, merged_df, on=["01_SGA_ID", "03_GALAXY"], how="left")
    reasons = []
    for _, r in aud.iterrows():
        fails = []
        if r["M7_N_Extrema"] < 3:
            fails.append("fewer_than_3_interior_extrema")
        if r["M7_Tractor_Amp_px"] < r["M7_Thresh_3MAD_px"]:
            fails.append("below_3MAD_after_edge_mask_buffer")
        if r["M7_Top_Ext_Dominance"] >= 0.50:
            fails.append("single_extremum_dominance>=50pct")
        if r["M7_In75_Amp_Ratio"] < 0.70:
            fails.append("interior_0.75R25_amp<70pct")
        if bool(r["M7_Is_Warp_Like"]):
            fails.append("wavelength_exceeds_baseline")
        if r["S_Az"] < 2.0:
            fails.append("S_Az<2.0")
        reasons.append("PASS_ALL" if not fails else ";".join(fails))
    aud["Audit_Status"] = reasons
    keep_cols = [
        "01_SGA_ID", "03_GALAXY", "BPX_Class", "V1_Az_kpc", "V1_N_Crests", "V1_WL_kpc",
        "Wave_Grade", "M7_Tractor_Amp_kpc", "M7_Amp_Err_kpc", "S_Az", "S_MAD",
        "M7_N_Extrema", "M7_Wavelength_kpc", "M7_Top_Ext_Dominance", "M7_In75_Amp_Ratio", "Audit_Status"
    ]
    aud[keep_cols].to_csv(V1_GRADEA_AUDIT_CSV, index=False)
    print(f"    - V1 Grade_A Audit Table: {V1_GRADEA_AUDIT_CSV}")

def main(test_limit=None):
    print("==================================================================")
    print("   STAGE 4 (v2.1): FROZEN METRICS, COMMON APERTURE & AUDIT        ")
    print("==================================================================\n")
    if not os.path.exists(PREPROC_CSV):
        print(f"Missing {PREPROC_CSV}. Run step3_preprocess_cube.py first.")
        return
    df = pd.read_csv(PREPROC_CSV)
    if test_limit is not None:
        df = df.head(int(test_limit)).copy()
    tasks = [row.to_dict() for _, row in df.iterrows()]
    n_workers = max(1, cpu_count() - 2)
    print(f"Evaluating frozen v2.1 pipeline across {len(tasks)} cubes ({n_workers} cores)...")
    t0 = time.time()
    rows, all_ext_records = [], []
    checked = 0
    total = len(tasks)
    with Pool(processes=n_workers) as pool:
        for out in pool.imap_unordered(evaluate_galaxy_v21, tasks, chunksize=4):
            checked += 1
            if out is not None:
                res_dict, ext_recs = out
                rows.append(res_dict)
                all_ext_records.extend(ext_recs)
            if checked % 50 == 0 or checked == total:
                el = time.time() - t0
                eta = (el / checked) * (total - checked)
                print(f"   -> Evaluated {checked:>3}/{total} ({100.0 * checked / total:5.1f}%) | {el:5.1f}s elapsed | ETA {eta:5.1f}s", flush=True)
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
    merged["S_MAD"] = np.round((merged["M7_Tractor_Amp_px"] - med_m7) / max(sig_m7, 1e-4), 2)
    merged["S_Az"] = np.round(merged["M7_Tractor_Amp_kpc"] / np.maximum(merged["M7_Amp_Err_kpc"], 1e-4), 2)
    merged["p_FP_Grade"] = np.nan
    m7_sig = (merged["M7_Tractor_Amp_px"] >= thr_m7) & (merged["M7_N_Extrema"] >= FROZEN_PARAMS["min_counted_extrema"])
    m8_sig = merged["M8_Tractor_gz_Tension"] >= thr_m8
    m2_sig = merged["M2_z_fourier_m1"] >= thr_m2
    is_clean = (merged["Step3_QC_Flag"] == "OK") & (merged["Disk_SNR_z"] >= FROZEN_PARAMS["snr_z_min"])
    amp_snr_ok = merged["S_Az"] >= FROZEN_PARAMS["amp_err_snr_min"]
    not_warp = ~merged["M7_Is_Warp_Like"].astype(bool)
    gold_ok = (merged["M7_Top_Ext_Dominance"] < 0.50) & (merged["M7_In75_Amp_Ratio"] >= 0.70)
    grades = []
    for idx in range(len(merged)):
        if m7_sig.iloc[idx] and is_clean.iloc[idx] and not_warp.iloc[idx] and amp_snr_ok.iloc[idx] and gold_ok.iloc[idx] and (m8_sig.iloc[idx] or m2_sig.iloc[idx]):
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
    merged = merged.sort_values(by=["_g_rank", "S_MAD"], ascending=[True, False]).drop(columns=["_g_rank"])
    if test_limit is None:
        merged.to_csv(cfg.RESULTS_CSV, index=False)
        if all_ext_records:
            pd.DataFrame(all_ext_records).to_csv(EXTREMUM_AUDIT_CSV, index=False)
        build_v1_gradeA_audit(merged)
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
    print(f"\n>>> Stage 4 (v2.1) Complete! Evaluated {len(merged)} galaxies.")
    print(f"    - M7 Tractor Zero-Point : Median={med_m7:.4f} px | sigma_MAD={sig_m7:.4f} px | 3*sigma_MAD={thr_m7:.4f} px")
    print(f"    - M8 Multi-Band Tension : Median={med_m8:.4f} px | sigma_MAD={sig_m8:.4f} px | 3*sigma_MAD={thr_m8:.4f} px")
    print(f"    - M2 Azimuthal m=1      : Median={med_m2:.4f}    | sigma_MAD={sig_m2:.4f}    | 3*sigma_MAD={thr_m2:.4f}")
    print("\n    Grade Breakdown:")
    for g in ["Grade_A", "Grade_B", "Warp_LongMode", "Grade_C", "Null"]:
        cnt = int((merged["Wave_Grade"] == g).sum())
        print(f"      - {g:<14} : {cnt:>4} ({100.0 * cnt / max(1, len(merged)):5.1f}%)")
    if test_limit is None:
        print(f"\n    - Results CSV         : {cfg.RESULTS_CSV}")
        print(f"    - Extremum Audit CSV  : {EXTREMUM_AUDIT_CSV}")
        print(f"    - Frozen Config JSON  : {FROZEN_CFG_JSON}")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(test_limit=lim)