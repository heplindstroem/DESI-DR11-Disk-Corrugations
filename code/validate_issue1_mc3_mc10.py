import os
import json
import time
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
from scipy.ndimage import gaussian_filter, rotate, shift, binary_dilation
from scipy.stats.qmc import LatinHypercube
import pipeline_config as cfg
from step4_v21_frozen import FROZEN_PARAMS, trace_vertical_wave, nan_gaussian

FROZEN_CFG_JSON = os.path.join(cfg.WORK_DIR, "pipeline_frozen_v21.json")
ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")
OUT_HELDOUT_CSV = os.path.join(cfg.WORK_DIR, "validation_heldout_test.csv")
OUT_ROBUST_CSV = os.path.join(cfg.WORK_DIR, "geometry_robustness_table.csv")
OUT_SUMMARY_JSON = os.path.join(cfg.WORK_DIR, "validation_sims_summary.json")

with open(FROZEN_CFG_JSON, "r", encoding="utf-8") as jf:
    CFG_V21 = json.load(jf)

THR_M7 = CFG_V21["calibrated_thresholds"]["M7_3sigma_MAD_px"]
MED_M7 = CFG_V21["calibrated_thresholds"]["M7_median_px"]
SIG_M7 = CFG_V21["calibrated_thresholds"]["M7_sigma_MAD_px"]
THR_M8_3 = CFG_V21["calibrated_thresholds"]["M8_3sigma_MAD_px"]
THR_M8_2 = CFG_V21["calibrated_thresholds"]["M8_median_px"] + 2.0 * CFG_V21["calibrated_thresholds"]["M8_sigma_MAD_px"]
THR_M2_3 = CFG_V21["calibrated_thresholds"]["M2_3sigma_MAD"]
THR_M2_2 = CFG_V21["calibrated_thresholds"]["M2_median"] + 2.0 * CFG_V21["calibrated_thresholds"]["M2_sigma_MAD"]

def synthesize_edgeon_cube(r25_px, hz_px, snr_z, is_bpx=False, incl_deg=88.5,
                           az_true_px=0.0, wl_true_px=40.0, phi=0.0, wave_type="sinusoid",
                           pa_err_deg=0.0, dx_err=0.0, dz_err=0.0, add_dust=False,
                           add_star_mask=True, asym_psf=False, seed=42):
    """Generates synthetic z-band image + Tractor model + pixel noise matching DESI DR11."""
    rng = np.random.default_rng(int(seed))
    half_x = int(max(110, round(1.25 * r25_px)))
    half_y = int(max(45, round(0.45 * r25_px)))
    nx, ny = 2 * half_x + 1, 2 * half_y + 1
    mx, my = half_x, half_y
    yy, xx = np.indices((ny, nx), dtype=float)
    x = xx - mx - dx_err
    y = yy - my - dz_err
    if abs(pa_err_deg) > 1e-4:
        th = np.deg2rad(pa_err_deg)
        xr = x * np.cos(th) + y * np.sin(th)
        yr = -x * np.sin(th) + y * np.cos(th)
        x, y = xr, yr
    h_r = max(12.0, r25_px / 3.2)
    z_wave = np.zeros_like(x)
    if az_true_px > 0.0 and wl_true_px > 2.0:
        if wave_type == "packet":
            env = np.clip(np.abs(x) / max(1.0, 0.75 * r25_px), 0.2, 1.4)
            z_wave = az_true_px * env * np.sin(2.0 * np.pi * x / wl_true_px + phi)
        else:
            z_wave = az_true_px * np.sin(2.0 * np.pi * x / wl_true_px + phi)
    cos_i = max(0.0, np.cos(np.deg2rad(incl_deg)))
    hz_eff = np.hypot(hz_px, 0.35 * h_r * cos_i)
    r_mod = np.abs(xx - mx)
    z_mod_y = np.abs(yy - my)
    disk_mod = np.exp(-r_mod / h_r) * (1.0 / np.cosh(np.clip(z_mod_y / hz_eff, 0, 20))) ** 2
    bulge_mod = 1.6 * np.exp(-np.hypot(r_mod / (0.14 * r25_px), z_mod_y / (0.10 * r25_px)) ** 1.2)
    model_2d = disk_mod + bulge_mod
    r_abs = np.abs(x)
    z_disp = np.abs(y - z_wave)
    disk_true = np.exp(-r_abs / h_r) * (1.0 / np.cosh(np.clip(z_disp / hz_eff, 0, 20))) ** 2
    bulge_true = 1.6 * np.exp(-np.hypot(r_abs / (0.14 * r25_px), z_disp / (0.10 * r25_px)) ** 1.2)
    if is_bpx:
        x_sh = 0.24 * r25_px
        z_sh = 0.11 * r25_px
        bpx_lobes = 0.45 * np.exp(-((r_abs - x_sh) / (0.08 * r25_px)) ** 2 - ((z_disp - z_sh) / (0.06 * r25_px)) ** 2)
        bulge_true = bulge_true + bpx_lobes
    img_true = disk_true + bulge_true
    if add_dust:
        dust_tau = 0.35 * np.exp(-((y - 0.8) / 1.8) ** 2) * np.exp(-r_abs / (0.85 * r25_px))
        img_true = img_true * np.exp(-dust_tau)
    psf_sig = 1.70
    img_psf = gaussian_filter(img_true, sigma=psf_sig)
    mod_psf = gaussian_filter(model_2d, sigma=psf_sig)
    if asym_psf:
        img_psf = 0.92 * img_psf + 0.08 * shift(img_psf, shift=(1.2, 0.0), order=1)
    sky_sigma = 1.0 / max(snr_z, 5.0) * 0.35
    data_2d = img_psf + rng.normal(0.0, sky_sigma, size=img_psf.shape)
    if add_star_mask and rng.random() < 0.45:
        sx = int(rng.integers(int(0.40 * r25_px), int(0.75 * r25_px))) * (1 if rng.random() < 0.5 else -1)
        sy = int(rng.integers(-6, 7))
        rad = int(rng.integers(3, 6))
        y_m, x_m = np.ogrid[:ny, :nx]
        star_m = ((x_m - (mx + sx)) ** 2 + (y_m - (my + sy)) ** 2) <= rad ** 2
        data_2d = np.where(star_m, np.nan, data_2d)
    return data_2d, mod_psf, sky_sigma
def run_mc3_unit_tests():
    """MC3 Sec. 9: Synthetic unit tests on known z0(x) + smoothing attenuation curve."""
    print("   [MC3] Running synthetic unit tests & attenuation curve calibration...")
    r25_px = 140.0
    hz_px = 4.5
    r_in, r_out = 0.36 * r25_px, 0.80 * r25_px
    unit_res = {}
    d_null, m_null, sk = synthesize_edgeon_cube(r25_px, hz_px, 45.0, az_true_px=0.0, add_star_mask=False, seed=101)
    _, _, amp_n, ext_n, _, _, _, _, _, _ = trace_vertical_wave(d_null, m_null, r_in, r_out, r25_px=r25_px, sky_std=sk)
    unit_res["null_disc_amp_px"] = amp_n
    unit_res["null_disc_extrema"] = ext_n
    d_tilt, m_tilt, sk = synthesize_edgeon_cube(r25_px, hz_px, 45.0, az_true_px=0.0, pa_err_deg=0.75, add_star_mask=False, seed=102)
    _, _, amp_t, ext_t, _, _, _, _, _, _ = trace_vertical_wave(d_tilt, m_tilt, r_in, r_out, r25_px=r25_px, sky_std=sk)
    unit_res["tilted_075deg_residual_amp_px"] = amp_t
    unit_res["tilted_075deg_extrema"] = ext_t
    d_cont, m_cont, sk = synthesize_edgeon_cube(r25_px, hz_px, 40.0, az_true_px=0.0, add_dust=True, asym_psf=True, add_star_mask=True, seed=103)
    _, _, amp_c, ext_c, _, _, _, _, _, _ = trace_vertical_wave(d_cont, m_cont, r_in, r_out, r25_px=r25_px, sky_std=sk)
    unit_res["contaminated_disc_amp_px"] = amp_c
    unit_res["contaminated_disc_extrema"] = ext_c
    atten_curve = {}
    for wl_px in [16.0, 24.0, 36.0, 50.0, 70.0]:
        recs = []
        for ph in np.linspace(0, np.pi, 6):
            d_s, m_s, sk = synthesize_edgeon_cube(r25_px, hz_px, 60.0, az_true_px=1.50, wl_true_px=wl_px, phi=ph, add_star_mask=False, seed=200 + int(wl_px + 10 * ph))
            _, _, a_rec, _, wl_rec, _, _, _, _, _ = trace_vertical_wave(d_s, m_s, r_in, r_out, r25_px=r25_px, sky_std=sk)
            recs.append(a_rec / 1.50)
        atten_curve[f"wl_{int(wl_px)}px"] = round(float(np.median(recs)), 3)
    unit_res["attenuation_factor_f_by_wl_px"] = atten_curve
    print(f"      -> Null amp={amp_n:.3f} px | 0.75deg tilt resid={amp_t:.3f} px | Contaminated={amp_c:.3f} px | Atten f={atten_curve}")
    return unit_res

def _eval_single_mock(task):
    """Evaluates one synthetic galaxy (null or injected wave) through frozen M7 + M2 + M8."""
    idx, split_name, is_null, r25_px, hz_px, snr_z, is_bpx, incl_deg, dist_mpc, pixscale, kpc_arcsec, az_kpc, wl_kpc, phi, wtype, pa_err, dx_err, dz_err, add_dust, seed = task
    px_to_kpc = pixscale * kpc_arcsec
    az_px = az_kpc / max(px_to_kpc, 1e-5)
    wl_px = wl_kpc / max(px_to_kpc, 1e-5) if wl_kpc > 0 else 40.0
    data_2d, mod_2d, sk = synthesize_edgeon_cube(
        r25_px, hz_px, snr_z, is_bpx=is_bpx, incl_deg=incl_deg,
        az_true_px=az_px, wl_true_px=wl_px, phi=phi, wave_type=wtype,
        pa_err_deg=pa_err, dx_err=dx_err, dz_err=dz_err, add_dust=add_dust, add_star_mask=True, seed=seed
    )
    r_in = FROZEN_PARAMS["r_in_primary_frac"] * r25_px
    r_out = FROZEN_PARAMS["r_out_frac"] * r25_px
    r_z, z0_z, amp_px, n_ext, wl_rec_px, _, _, n_int, l_meas_px, _ = trace_vertical_wave(
        data_2d, mod_2d, r_in, r_out, r25_px=r25_px, sky_std=sk
    )
    ny, nx = data_2d.shape
    my, mx = ny // 2, nx // 2
    left_z = data_2d[my - 4:my + 5, max(0, mx - int(r_out)):max(1, mx - int(r_in))]
    right_z = data_2d[my - 4:my + 5, min(nx - 1, mx + int(r_in)):min(nx, mx + int(r_out))][:, ::-1]
    w_m2 = min(left_z.shape[1], right_z.shape[1])
    if w_m2 > 4:
        l_p = np.nanmean(left_z[:, :w_m2], axis=0)
        r_p = np.nanmean(right_z[:, :w_m2], axis=0)
        m2_val = float(np.nanmean(np.abs(l_p - r_p) / (np.abs(l_p + r_p) + sk)))
    else:
        m2_val = 0.0
    rng_g = np.random.default_rng(int(seed) + 99991)
    g_sim = data_2d + rng_g.normal(0.0, 1.15 * sk, size=data_2d.shape)
    r_g, z0_g, amp_g_px, _, _, _, _, _, _, _ = trace_vertical_wave(g_sim, mod_2d, r_in, r_out, r25_px=r25_px, sky_std=1.15 * sk)
    m8_val = float(np.std(z0_g - z0_z)) if (len(r_z) > 5 and len(r_g) == len(r_z)) else float(abs(amp_g_px - amp_px))
    amp_rec_kpc = amp_px * px_to_kpc
    wl_rec_kpc = wl_rec_px * px_to_kpc if np.isfinite(wl_rec_px) else np.nan
    l_meas_kpc = l_meas_px * px_to_kpc
    is_warp = bool(np.isfinite(wl_rec_kpc) and (wl_rec_kpc > l_meas_kpc / FROZEN_PARAMS["baseline_cycles_divisor"]))
    m7_det = bool((amp_px >= THR_M7) and (n_ext >= FROZEN_PARAMS["min_counted_extrema"]) and (not is_warp))
    conf_3sig = bool((m8_val >= THR_M8_3) or (m2_val >= THR_M2_3))
    conf_2sig = bool((m8_val >= THR_M8_2) or (m2_val >= THR_M2_2))
    tol_a = max(0.030, 0.30 * az_kpc)
    rec_amp_ok = bool(abs(amp_rec_kpc - az_kpc) <= tol_a) if not is_null else False
    rec_wl_ok = bool(np.isfinite(wl_rec_kpc) and (abs(wl_rec_kpc - wl_kpc) <= 0.30 * wl_kpc)) if not is_null else False
    return {
        "split": split_name,
        "is_null": is_null,
        "is_bpx": is_bpx,
        "dist_mpc": round(dist_mpc, 2),
        "r25_px": round(r25_px, 1),
        "snr_z": round(snr_z, 1),
        "incl_deg": round(incl_deg, 1),
        "wave_type": wtype,
        "Az_true_kpc": round(az_kpc, 4),
        "WL_true_kpc": round(wl_kpc, 3),
        "pa_err_deg": round(pa_err, 3),
        "dx_err": round(dx_err, 2),
        "dz_err": round(dz_err, 2),
        "M7_Amp_px": round(amp_px, 4),
        "Az_rec_kpc": round(amp_rec_kpc, 4),
        "WL_rec_kpc": round(wl_rec_kpc, 3) if np.isfinite(wl_rec_kpc) else np.nan,
        "N_Extrema": n_ext,
        "M2_val": round(m2_val, 4),
        "M8_val": round(m8_val, 4),
        "Detected_AB": m7_det,
        "GradeA_3sig": bool(m7_det and conf_3sig),
        "GradeA_2sig": bool(m7_det and conf_2sig),
        "Recovered_Full": bool(m7_det and rec_amp_ok and rec_wl_ok),
    }
def build_simulation_tasks(real_df, n_nulls, n_inj, split_name, seed_base):
    """Builds stratified Latin-hypercube mock tasks matching empirical 764-galaxy distributions."""
    rng = np.random.default_rng(seed_base)
    clean = real_df[(real_df["Step3_QC_Flag"] == "OK") & (real_df["Disk_SNR_z"] >= 10.0)].reset_index(drop=True)
    tasks = []
    for i in range(n_nulls):
        row = clean.iloc[int(rng.integers(0, len(clean)))]
        pixscale = float(row.get("Pixscale_Used", cfg.NATIVE_PIXSCALE))
        d25 = float(row["09_D25_LEDA"])
        r25_px = (0.5 * d25 * 60.0) / pixscale
        hz_px = float(rng.uniform(2.8, 6.5))
        snr_z = float(row["Disk_SNR_z"])
        is_bpx = bool(i % 2 == 0)
        incl = float(row["Calculated_Inclination_deg"])
        dist = float(row["Dist_Mpc"])
        kpc_as = float(row["kpc_per_arcsec"])
        pa_err = float(rng.normal(0.0, 0.35))
        dx_err = float(rng.normal(0.0, 0.5))
        dz_err = float(rng.normal(0.0, 0.5))
        add_dust = bool(rng.random() < 0.35)
        tasks.append((i, split_name, True, r25_px, hz_px, snr_z, is_bpx, incl, dist, pixscale, kpc_as,
                      0.0, 0.0, 0.0, "null", pa_err, dx_err, dz_err, add_dust, seed_base + i))
    lhs = LatinHypercube(d=5, seed=seed_base + 777).random(n=n_inj)
    az_grid = np.array([0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30])
    wl_grid = np.array([1.0, 2.0, 3.5, 6.0, 10.0, 15.0])
    for j in range(n_inj):
        row = clean.iloc[int(lhs[j, 0] * len(clean))]
        pixscale = float(row.get("Pixscale_Used", cfg.NATIVE_PIXSCALE))
        d25 = float(row["09_D25_LEDA"])
        r25_px = (0.5 * d25 * 60.0) / pixscale
        hz_px = float(2.8 + 3.7 * lhs[j, 1])
        snr_z = float(row["Disk_SNR_z"])
        is_bpx = bool(j % 2 == 0)
        incl = float(row["Calculated_Inclination_deg"])
        dist = float(row["Dist_Mpc"])
        kpc_as = float(row["kpc_per_arcsec"])
        az_kpc = float(az_grid[min(len(az_grid) - 1, int(lhs[j, 2] * len(az_grid)))])
        wl_kpc = float(wl_grid[min(len(wl_grid) - 1, int(lhs[j, 3] * len(wl_grid)))])
        phi = float(2.0 * np.pi * lhs[j, 4])
        wtype = "packet" if (j % 3 == 0) else "sinusoid"
        pa_err = float(rng.choice([0.0, -0.25, 0.25, -0.5, 0.5, -1.0, 1.0], p=[0.4, 0.12, 0.12, 0.12, 0.12, 0.06, 0.06]))
        dx_err = float(rng.choice([0.0, -0.5, 0.5, -1.0, 1.0], p=[0.5, 0.15, 0.15, 0.1, 0.1]))
        dz_err = float(rng.choice([0.0, -0.5, 0.5, -1.0, 1.0], p=[0.5, 0.15, 0.15, 0.1, 0.1]))
        add_dust = bool(rng.random() < 0.30)
        tasks.append((n_nulls + j, split_name, False, r25_px, hz_px, snr_z, is_bpx, incl, dist, pixscale, kpc_as,
                      az_kpc, wl_kpc, phi, wtype, pa_err, dx_err, dz_err, add_dust, seed_base + 100000 + j))
    return tasks

def _perturb_single_galaxy(row_dict):
    """MC10 Sec. 5-9: Runs one-at-a-time geometry perturbations + 30-draw joint stability MC on a real cube."""
    from astropy.io import fits
    from astropy.stats import sigma_clipped_stats
    sid = str(int(row_dict["01_SGA_ID"]))
    cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
    if not os.path.exists(cube_path):
        return None
    pixscale = float(row_dict.get("Pixscale_Used", cfg.NATIVE_PIXSCALE))
    kpc_arcsec = float(row_dict["kpc_per_arcsec"])
    px_to_kpc = pixscale * kpc_arcsec
    d25 = float(row_dict["09_D25_LEDA"])
    r25_px = (0.5 * d25 * 60.0) / pixscale
    r_in = FROZEN_PARAMS["r_in_primary_frac"] * r25_px
    r_out = FROZEN_PARAMS["r_out_frac"] * r25_px
    with fits.open(cube_path, memmap=False) as hdul:
        layers = {h.name.strip().upper(): h.data.astype(float) for h in hdul if h.data is not None and h.name}
    z_img, z_mod = layers["Z"], layers["Z_MODEL"]
    _, _, z_sky = sigma_clipped_stats(np.nan_to_num(z_img, nan=0.0), sigma=3.0, maxiters=5)
    z_sky = max(float(z_sky), 1e-5)

    def eval_variant(img_v, mod_v, rin_v=r_in, rout_v=r_out):
        _, _, a_px, n_ext, wl_px, _, _, _, l_px, _ = trace_vertical_wave(
            img_v, mod_v, rin_v, rout_v, r25_px=r25_px, sky_std=z_sky
        )
        wl_k = wl_px * px_to_kpc if np.isfinite(wl_px) else np.nan
        l_k = l_px * px_to_kpc
        is_w = bool(np.isfinite(wl_k) and (wl_k > l_k / FROZEN_PARAMS["baseline_cycles_divisor"]))
        det = bool((a_px >= THR_M7) and (n_ext >= 3) and (not is_w))
        return a_px * px_to_kpc, wl_k, n_ext, det

    base_a, base_wl, base_ext, base_det = eval_variant(z_img, z_mod)
    pa_diff = float(row_dict.get("PA_Diff_deg", 0.0))
    if not np.isfinite(pa_diff):
        pa_diff = 0.0

    pert_specs = {
        "PA_SGA_swap": (rotate(np.nan_to_num(z_img, nan=0.0), pa_diff, reshape=False, order=1),
                        rotate(np.nan_to_num(z_mod, nan=0.0), pa_diff, reshape=False, order=1), r_in),
        "PA_plus_0.5deg": (rotate(np.nan_to_num(z_img, nan=0.0), 0.5, reshape=False, order=1),
                           rotate(np.nan_to_num(z_mod, nan=0.0), 0.5, reshape=False, order=1), r_in),
        "PA_minus_0.5deg": (rotate(np.nan_to_num(z_img, nan=0.0), -0.5, reshape=False, order=1),
                            rotate(np.nan_to_num(z_mod, nan=0.0), -0.5, reshape=False, order=1), r_in),
        "PA_plus_1.0deg": (rotate(np.nan_to_num(z_img, nan=0.0), 1.0, reshape=False, order=1),
                           rotate(np.nan_to_num(z_mod, nan=0.0), 1.0, reshape=False, order=1), r_in),
        "Shift_dx_1px": (shift(np.nan_to_num(z_img, nan=0.0), (0.0, 1.0), order=1),
                         shift(np.nan_to_num(z_mod, nan=0.0), (0.0, 1.0), order=1), r_in),
        "Shift_dz_1px": (shift(np.nan_to_num(z_img, nan=0.0), (1.0, 0.0), order=1),
                         shift(np.nan_to_num(z_mod, nan=0.0), (1.0, 0.0), order=1), r_in),
        "Mask_dilate_3px": (np.where(binary_dilation(np.isnan(z_img), iterations=3), np.nan, z_img), z_mod, r_in),
        "Flip_NS_180": (z_img[::-1, ::-1], z_mod[::-1, ::-1], r_in),
    }
    out = {"01_SGA_ID": int(sid), "Wave_Grade": row_dict["Wave_Grade"], "BPX_Class": row_dict["BPX_Class"], "Base_Det": base_det, "Base_Az_kpc": base_a}
    for pname, (iv, mv, rv) in pert_specs.items():
        if "PA_" in pname or "Shift_" in pname:
            iv = np.where(np.isnan(z_img), np.nan, iv)
        pa_a, pa_wl, pa_ext, pa_det = eval_variant(iv, mv, rv)
        out[f"{pname}_det"] = pa_det
        out[f"{pname}_dAz"] = round(abs(pa_a - base_a), 4)

    rng = np.random.default_rng(int(sid) + 555)
    j_dets, j_amps = [], []
    for _ in range(30):
        d_pa = float(rng.normal(0.0, 0.40))
        dx_j = float(rng.normal(0.0, 0.5))
        dz_j = float(rng.normal(0.0, 0.5))
        iv = shift(rotate(np.nan_to_num(z_img, nan=0.0), d_pa, reshape=False, order=1), (dz_j, dx_j), order=1)
        mv = shift(rotate(np.nan_to_num(z_mod, nan=0.0), d_pa, reshape=False, order=1), (dz_j, dx_j), order=1)
        iv = np.where(np.isnan(z_img), np.nan, iv)
        ja, _, _, jdet = eval_variant(iv, mv, r_in)
        j_dets.append(jdet == base_det)
        j_amps.append(ja)
    out["Stability_Fraction"] = round(float(np.mean(j_dets)), 3)
    out["Sigma_Az_Geom_kpc"] = round(float(np.std(j_amps)), 4)
    return out

def main():
    print("==================================================================")
    print("   VALIDATION SUITE: ISSUE 1 + MC3 + MC8 + MC10 (TUNING & TEST)   ")
    print("==================================================================\n")
    t0 = time.time()
    real_df = pd.read_csv(cfg.RESULTS_CSV)
    n_workers = max(1, cpu_count() - 2)
    unit_res = run_mc3_unit_tests()
    tune_tasks = build_simulation_tasks(real_df, n_nulls=200, n_inj=400, split_name="tuning", seed_base=202612)
    test_tasks = build_simulation_tasks(real_df, n_nulls=800, n_inj=2400, split_name="heldout_test", seed_base=202699)
    all_sim_tasks = tune_tasks + test_tasks
    print(f"\n   [Issue 1 & MC8] Running {len(tune_tasks)} tuning + {len(test_tasks)} held-out mocks ({n_workers} cores)...")
    sim_rows = []
    with Pool(processes=n_workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_eval_single_mock, all_sim_tasks, chunksize=16), 1):
            sim_rows.append(r)
            if i % 500 == 0 or i == len(all_sim_tasks):
                print(f"      -> Completed {i}/{len(all_sim_tasks)} mocks ({time.time() - t0:.1f}s)...", flush=True)
    sim_df = pd.DataFrame(sim_rows)
    tune_df = sim_df[sim_df["split"] == "tuning"]
    test_df = sim_df[sim_df["split"] == "heldout_test"]
    test_df.to_csv(OUT_HELDOUT_CSV, index=False)
    t_null = tune_df[tune_df["is_null"]]
    t_inj = tune_df[(~tune_df["is_null"]) & (tune_df["Az_true_kpc"] >= 0.075)]
    fpr_ab_tune = float(t_null["Detected_AB"].mean())
    fpr_a3_tune = float(t_null["GradeA_3sig"].mean())
    fpr_a2_tune = float(t_null["GradeA_2sig"].mean())
    comp_a3_tune = float(t_inj["GradeA_3sig"].mean())
    comp_a2_tune = float(t_inj["GradeA_2sig"].mean())
    h_null = test_df[test_df["is_null"]]
    h_inj = test_df[~test_df["is_null"]]
    h_inj_strong = h_inj[h_inj["Az_true_kpc"] >= 0.15]
    h_inj_bpx = h_inj[h_inj["is_bpx"] & (h_inj["Az_true_kpc"] >= 0.075)]
    h_inj_nonbpx = h_inj[(~h_inj["is_bpx"]) & (h_inj["Az_true_kpc"] >= 0.075)]
    fpr_ab_test = float(h_null["Detected_AB"].mean())
    fpr_a3_test = float(h_null["GradeA_3sig"].mean())
    fpr_a2_test = float(h_null["GradeA_2sig"].mean())
    comp_all_test = float(h_inj["Detected_AB"].mean())
    comp_strong_test = float(h_inj_strong["Detected_AB"].mean())
    comp_bpx = float(h_inj_bpx["Detected_AB"].mean())
    comp_nonbpx = float(h_inj_nonbpx["Detected_AB"].mean())
    bpx_comp_ratio = round(comp_bpx / max(comp_nonbpx, 1e-4), 3)
    det_sub = real_df[real_df["Wave_Grade"].isin(["Grade_A", "Grade_B"])]
    oth_sub = real_df[~real_df["Wave_Grade"].isin(["Grade_A", "Grade_B"])].sample(n=min(150, len(real_df) - len(det_sub)), random_state=42)
    pert_df = pd.concat([det_sub, oth_sub], ignore_index=True)
    pert_tasks = [row.to_dict() for _, row in pert_df.iterrows()]
    print(f"\n   [MC10] Running perturbation & joint stability suite across {len(pert_tasks)} real cubes...")
    pert_rows = []
    with Pool(processes=n_workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_perturb_single_galaxy, pert_tasks, chunksize=4), 1):
            if r is not None:
                pert_rows.append(r)
            if i % 50 == 0 or i == len(pert_tasks):
                print(f"      -> Perturbed {i}/{len(pert_tasks)} cubes ({time.time() - t0:.1f}s)...", flush=True)
    rob_df = pd.DataFrame(pert_rows)
    rob_df.to_csv(OUT_ROBUST_CSV, index=False)
    det_rob = rob_df[rob_df["Base_Det"]]
    summary = {
        "mc3_unit_tests": unit_res,
        "tuning_metrics": {
            "fpr_GradeAB": round(fpr_ab_tune, 4),
            "fpr_GradeA_3sig": round(fpr_a3_tune, 4),
            "fpr_GradeA_2sig": round(fpr_a2_tune, 4),
            "comp_GradeA_3sig_ge75pc": round(comp_a3_tune, 4),
            "comp_GradeA_2sig_ge75pc": round(comp_a2_tune, 4),
        },
        "heldout_test_metrics": {
            "n_nulls": len(h_null),
            "n_injections": len(h_inj),
            "fpr_GradeAB": round(fpr_ab_test, 4),
            "fpr_GradeA_3sig": round(fpr_a3_test, 4),
            "fpr_GradeA_2sig": round(fpr_a2_test, 4),
            "completeness_all_AB": round(comp_all_test, 4),
            "completeness_Az_ge_150pc_AB": round(comp_strong_test, 4),
            "completeness_BPX_ge75pc": round(comp_bpx, 4),
            "completeness_NonBPX_ge75pc": round(comp_nonbpx, 4),
            "BPX_to_NonBPX_completeness_ratio": bpx_comp_ratio,
        },
        "mc10_perturbation_stability": {
            "median_stability_fraction_detections": round(float(det_rob["Stability_Fraction"].median()), 3) if len(det_rob) else 0.0,
            "median_sigma_Az_geom_kpc": round(float(det_rob["Sigma_Az_Geom_kpc"].median()), 4) if len(det_rob) else 0.0,
            "retention_PA_SGA_swap": round(float(det_rob["PA_SGA_swap_det"].mean()), 3) if len(det_rob) else 0.0,
            "retention_PA_plus_0.5deg": round(float(det_rob["PA_plus_0.5deg_det"].mean()), 3) if len(det_rob) else 0.0,
            "retention_PA_minus_0.5deg": round(float(det_rob["PA_minus_0.5deg_det"].mean()), 3) if len(det_rob) else 0.0,
            "retention_Shift_dx_1px": round(float(det_rob["Shift_dx_1px_det"].mean()), 3) if len(det_rob) else 0.0,
            "retention_Shift_dz_1px": round(float(det_rob["Shift_dz_1px_det"].mean()), 3) if len(det_rob) else 0.0,
            "retention_Mask_dilate_3px": round(float(det_rob["Mask_dilate_3px_det"].mean()), 3) if len(det_rob) else 0.0,
            "retention_Flip_NS_180": round(float(det_rob["Flip_NS_180_det"].mean()), 3) if len(det_rob) else 0.0,
        },
    }
    with open(OUT_SUMMARY_JSON, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)
    print("\n==================================================================")
    print("   VALIDATION & PERTURBATION SUMMARY (HELD-OUT TEST + MC10)       ")
    print("==================================================================")
    print(json.dumps(summary, indent=2))
    print(f"\n   Saved: {OUT_HELDOUT_CSV}")
    print(f"   Saved: {OUT_ROBUST_CSV}")
    print(f"   Saved: {OUT_SUMMARY_JSON}")

if __name__ == "__main__":
    main()

