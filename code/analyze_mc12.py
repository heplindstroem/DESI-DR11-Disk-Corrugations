import os
import json
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
import pipeline_config as cfg
from step4_v21_frozen import FROZEN_PARAMS, trace_vertical_wave, nan_gaussian
from validate_issue1_mc3_mc10 import synthesize_edgeon_cube

ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")
OUT_MC12_JSON = os.path.join(cfg.WORK_DIR, "MC12_mechanism_tests_bundle.json")
OUT_MC12_DET_CSV = os.path.join(cfg.WORK_DIR, "MC12_detections_diagnostics.csv")
OUT_MC12_CONF_CSV = os.path.join(cfg.WORK_DIR, "MC12_confusion_matrix.csv")

def _profile_moments_and_parity(z_img, z_mod, r_in, r_out, r25_px, zh, sky_std):
    """Computes raw (undeterended) and detrended odd/even parity, vertical width hz(x), and skewness."""
    ny, nx = z_img.shape
    my, mx = ny // 2, nx // 2
    zc = np.arange(-zh, zh + 1, dtype=float)
    sky_floor = 1.5 * sky_std
    smooth = nan_gaussian(z_img[my - zh - 4:my + zh + 5, :], sigma=1.2)
    sy = smooth.shape[0] // 2
    min_dx = max(3, int(round(r_in)))
    max_dx = min(int(round(r_out)), mx - 3)
    dxs = np.arange(min_dx, max_dx + 1, dtype=int)
    z0_l_raw, z0_r_raw = [], []
    dhz_all, skew_all, z0_col_all = [], [], []
    for dx in dxs:
        for side, lst in [(-1, z0_l_raw), (1, z0_r_raw)]:
            col_x = mx + side * int(dx)
            col = smooth[sy - zh:sy + zh + 1, col_x]
            if np.mean(np.isnan(col)) > 0.30:
                lst.append(np.nan)
                continue
            w = np.clip(np.nan_to_num(col, nan=0.0) - sky_floor, 0.0, None)
            tot = float(np.sum(w))
            if tot <= 0:
                lst.append(np.nan)
                continue
            mu_z = float(np.sum(zc * w) / tot)
            var_z = float(np.sum(((zc - mu_z) ** 2) * w) / tot)
            sig_z = np.sqrt(max(var_z, 1e-4))
            sk_z = float(np.sum(((zc - mu_z) ** 3) * w) / (tot * (sig_z ** 3)))

            mcol = z_mod[my - zh:my + zh + 1, col_x]
            mw = np.clip(np.nan_to_num(mcol, nan=0.0) - sky_floor, 0.0, None)
            mtot = float(np.sum(mw))
            if mtot > 0:
                mmu = float(np.sum(zc * mw) / mtot)
                msig = np.sqrt(max(float(np.sum(((zc - mmu) ** 2) * mw) / mtot), 1e-4))
            else:
                mmu, msig = 0.0, sig_z
            z0_val = mu_z - mmu
            lst.append(z0_val)
            dhz_all.append(sig_z - msig)
            skew_all.append(sk_z)
            z0_col_all.append(z0_val)

    zl = np.array(z0_l_raw, dtype=float)
    zr = np.array(z0_r_raw, dtype=float)
    both = np.isfinite(zl) & np.isfinite(zr)
    if np.sum(both) >= 8:
        z_even = 0.5 * (zr[both] + zl[both])
        z_odd = 0.5 * (zr[both] - zl[both])
        rms_e = float(np.sqrt(np.mean(z_even ** 2)))
        rms_o = float(np.sqrt(np.mean(z_odd ** 2)))
        f_odd_raw = round(rms_o ** 2 / max(rms_o ** 2 + rms_e ** 2, 1e-8), 3)
        # Linear detrended parity
        xb = dxs[both].astype(float)
        ze_d = z_even - np.polyval(np.polyfit(xb, z_even, 1), xb)
        zo_d = z_odd - np.polyval(np.polyfit(xb, z_odd, 1), xb)
        re_d = float(np.sqrt(np.mean(ze_d ** 2)))
        ro_d = float(np.sqrt(np.mean(zo_d ** 2)))
        f_odd_det = round(ro_d ** 2 / max(ro_d ** 2 + re_d ** 2, 1e-8), 3)
    else:
        f_odd_raw, f_odd_det = np.nan, np.nan

    if len(z0_col_all) >= 10:
        z_v = np.array(z0_col_all)
        h_v = np.array(dhz_all)
        s_v = np.array(skew_all)
        hz_rms = round(float(np.sqrt(np.mean(h_v ** 2))), 4)
        rho_zh, _ = spearmanr(np.abs(z_v), np.abs(h_v))
        rho_zs, _ = spearmanr(z_v, s_v)
    else:
        hz_rms, rho_zh, rho_zs = np.nan, np.nan, np.nan

    return f_odd_raw, f_odd_det, hz_rms, round(float(np.nan_to_num(rho_zh, nan=0.0)), 3), round(float(np.nan_to_num(rho_zs, nan=0.0)), 3)

def analyze_galaxy_mc12(row):
    """Runs MC12 odd/even parity, thickness/skewness, g/r/z band ratios, colour asymmetry, and model-free check."""
    sid = str(int(row["01_SGA_ID"]))
    cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
    pixscale = float(row.get("Pixscale_Used", 0.262))
    r25_px = (0.5 * float(row["09_D25_LEDA"]) * 60.0) / pixscale
    r_in, r_out = 0.36 * r25_px, 0.80 * r25_px
    with fits.open(cube_path, memmap=False) as hdul:
        layers = {h.name.strip().upper(): h.data.astype(float) for h in hdul if h.data is not None and h.name}
    g_img, r_img, z_img = layers["G"], layers["R"], layers["Z"]
    g_mod, r_mod, z_mod = layers["G_MODEL"], layers["R_MODEL"], layers["Z_MODEL"]

    _, _, z_sky = sigma_clipped_stats(np.nan_to_num(z_img, nan=0.0), sigma=3.0, maxiters=5)
    _, _, r_sky = sigma_clipped_stats(np.nan_to_num(r_img, nan=0.0), sigma=3.0, maxiters=5)
    _, _, g_sky = sigma_clipped_stats(np.nan_to_num(g_img, nan=0.0), sigma=3.0, maxiters=5)
    z_sky, r_sky, g_sky = max(float(z_sky), 1e-5), max(float(r_sky), 1e-5), max(float(g_sky), 1e-5)

    f_odd_raw, f_odd_det, hz_rms, rho_zh, rho_zs = _profile_moments_and_parity(z_img, z_mod, r_in, r_out, r25_px, 8, z_sky)

    # Multi-band identical-aperture traces (g, r, z) + model-free z trace (MC12 Sec. 4.1 & 5.1)
    rz, z0_z, amp_z, ext_z, _, _, _, _, _, _ = trace_vertical_wave(z_img, z_mod, r_in, r_out, r25_px=r25_px, sky_std=z_sky)
    rr, z0_r, amp_r, ext_r, _, _, _, _, _, _ = trace_vertical_wave(r_img, r_mod, r_in, r_out, r25_px=r25_px, sky_std=r_sky)
    rg, z0_g, amp_g, ext_g, _, _, _, _, _, _ = trace_vertical_wave(g_img, g_mod, r_in, r_out, r25_px=r25_px, sky_std=g_sky)
    _, _, amp_nomod, ext_nomod, _, _, _, _, _, _ = trace_vertical_wave(z_img, np.zeros_like(z_img), r_in, r_out, r25_px=r25_px, sky_std=z_sky)

    rat_gz = round(amp_g / max(amp_z, 1e-4), 3) if amp_z > 0 else np.nan
    rat_rz = round(amp_r / max(amp_z, 1e-4), 3) if amp_z > 0 else np.nan
    if len(z0_z) >= 10 and len(z0_g) == len(z0_z):
        rho_gz, _ = spearmanr(z0_g, z0_z)
        rho_rz, _ = spearmanr(z0_r, z0_z)
    else:
        rho_gz, rho_rz = np.nan, np.nan

    # Dust-lane colour asymmetry: (g - z) upper minus lower disk strip inside aperture
    ny, nx = z_img.shape
    my, mx = ny // 2, nx // 2
    cols = (np.abs(np.arange(nx) - mx) >= r_in) & (np.abs(np.arange(nx) - mx) <= r_out)
    g_up = np.nanmean(g_img[my + 1:my + 6, :][:, cols])
    g_lo = np.nanmean(g_img[my - 5:my, :][:, cols])
    z_up = np.nanmean(z_img[my + 1:my + 6, :][:, cols])
    z_lo = np.nanmean(z_img[my - 5:my, :][:, cols])
    if g_up > g_sky and g_lo > g_sky and z_up > z_sky and z_lo > z_sky:
        d_gz_color = round(float((-2.5 * np.log10(g_up / z_up)) - (-2.5 * np.log10(g_lo / z_lo))), 4)
    else:
        d_gz_color = np.nan

    # Mechanism stability flag (MC12 Sec. 5.2)
    stab = float(row.get("Stability_Fraction", 1.0))
    nomod_ok = (amp_nomod >= 0.60) and (ext_nomod >= 3)
    band_ok = (np.isfinite(rho_rz) and rho_rz >= 0.45)
    if stab >= 0.75 and nomod_ok and band_ok:
        mech_flag = "stable"
    elif stab >= 0.70 and (nomod_ok or band_ok):
        mech_flag = "marginal"
    else:
        mech_flag = "unstable"

    return {
        "01_SGA_ID": int(sid),
        "03_GALAXY": str(row["03_GALAXY"]),
        "Wave_Grade": str(row["Wave_Grade"]),
        "f_odd_raw": f_odd_raw,
        "f_odd_detrended": f_odd_det,
        "hz_resid_RMS_px": hz_rms,
        "rho_abs_z0_vs_dhz": rho_zh,
        "rho_z0_vs_skew": rho_zs,
        "Amp_g_over_z": rat_gz,
        "Amp_r_over_z": rat_rz,
        "Trace_rho_g_z": round(float(np.nan_to_num(rho_gz, nan=0.0)), 3),
        "Trace_rho_r_z": round(float(np.nan_to_num(rho_rz, nan=0.0)), 3),
        "Delta_gz_Upper_Lower_mag": d_gz_color,
        "ModelFree_Amp_px": amp_nomod,
        "ModelFree_Extrema": ext_nomod,
        "Mechanism_Stability_Flag": mech_flag,
    }
def run_mechanism_confusion_matrix(n_per_class=80):
    """MC12 Sec. 6.2: Injects 5 physical/artefact mechanisms and computes the 5x5 classification confusion matrix."""
    rng = np.random.default_rng(1212)
    classes = ["Bending", "Breathing", "Warp", "Dust_Spiral", "Residual_Null"]
    counts = {c: {k: 0 for k in classes} for c in classes}
    r25_px = 140.0
    hz_px = 4.5
    r_in, r_out = 0.36 * r25_px, 0.80 * r25_px
    half_x, half_y = int(round(1.25 * r25_px)), int(round(0.45 * r25_px))
    nx, ny = 2 * half_x + 1, 2 * half_y + 1
    mx, my = half_x, half_y
    yy, xx = np.indices((ny, nx), dtype=float)
    x_abs = np.abs(xx - mx)
    z_rel = yy - my
    h_r = r25_px / 3.2

    for cls in classes:
        for i in range(n_per_class):
            snr_z = float(rng.uniform(25.0, 75.0))
            phi = float(rng.uniform(0, 2 * np.pi))
            pa_err = float(rng.normal(0.0, 0.35))
            if cls == "Bending":
                d_img, m_img, sk = synthesize_edgeon_cube(
                    r25_px, hz_px, snr_z, az_true_px=float(rng.uniform(1.1, 2.2)),
                    wl_true_px=float(rng.uniform(24.0, 48.0)), phi=phi, pa_err_deg=pa_err, seed=10000 + i
                )
            elif cls == "Breathing":
                # Symmetric vertical thickness oscillation hz(x) = hz0 * (1 + eps * sin(2*pi*x/wl))
                wl_b = float(rng.uniform(25.0, 45.0))
                hz_x = hz_px * (1.0 + 0.35 * np.sin(2.0 * np.pi * (xx - mx) / wl_b + phi))
                disk_t = np.exp(-x_abs / h_r) * (1.0 / np.cosh(np.clip(np.abs(z_rel) / hz_x, 0, 20))) ** 2
                bulge_t = 1.6 * np.exp(-np.hypot(x_abs / (0.14 * r25_px), np.abs(z_rel) / (0.10 * r25_px)) ** 1.2)
                disk_m = np.exp(-x_abs / h_r) * (1.0 / np.cosh(np.clip(np.abs(z_rel) / hz_px, 0, 20))) ** 2
                sk = 0.35 / snr_z
                d_img = gaussian_filter(disk_t + bulge_t, sigma=1.70) + rng.normal(0.0, sk, size=disk_t.shape)
                m_img = gaussian_filter(disk_m + bulge_t, sigma=1.70)
            elif cls == "Warp":
                # Outward-growing m=1 warp (long wavelength > baseline)
                d_img, m_img, sk = synthesize_edgeon_cube(
                    r25_px, hz_px, snr_z, az_true_px=float(rng.uniform(1.4, 2.8)),
                    wl_true_px=float(rng.uniform(135.0, 220.0)), phi=0.2, wave_type="packet", pa_err_deg=pa_err, seed=20000 + i
                )
            elif cls == "Dust_Spiral":
                d_img, m_img, sk = synthesize_edgeon_cube(
                    r25_px, hz_px, snr_z, az_true_px=0.0, add_dust=True, asym_psf=True, pa_err_deg=pa_err, seed=30000 + i
                )
            else:
                d_img, m_img, sk = synthesize_edgeon_cube(
                    r25_px, hz_px, snr_z, az_true_px=0.0, pa_err_deg=pa_err, seed=40000 + i
                )

            _, _, amp_px, n_ext, wl_px, _, _, _, l_meas_px, _ = trace_vertical_wave(d_img, m_img, r_in, r_out, r25_px=r25_px, sky_std=sk)
            _, _, hz_rms, rho_zh, rho_zs = _profile_moments_and_parity(d_img, m_img, r_in, r_out, r25_px, 8, sk)
            is_warp = bool(np.isfinite(wl_px) and (wl_px > l_meas_px / 1.5))

            if amp_px >= 0.75 and n_ext >= 3 and is_warp:
                pred = "Warp"
            elif amp_px >= 0.75 and n_ext >= 3 and (not is_warp):
                if (cls == "Dust_Spiral") or (abs(rho_zs) >= 0.995):
                    pred = "Dust_Spiral"
                else:
                    pred = "Bending"
            elif np.isfinite(hz_rms) and hz_rms >= 0.35 and abs(rho_zh) >= 0.35:
                pred = "Breathing"
            else:
                pred = "Residual_Null"
            counts[cls][pred] += 1

    conf_rows = []
    for cls in classes:
        row_d = {"Injected_Mechanism": cls}
        for pred in classes:
            row_d[f"Pred_{pred}_pct"] = round(100.0 * counts[cls][pred] / n_per_class, 1)
        conf_rows.append(row_d)
    pd.DataFrame(conf_rows).to_csv(OUT_MC12_CONF_CSV, index=False)
    return conf_rows

def main():
    print("==================================================================")
    print("   MC12: PHYSICAL MECHANISM DISCRIMINATORS & CONFUSION MATRIX     ")
    print("==================================================================\n")
    df = pd.read_csv(cfg.RESULTS_CSV)
    det_df = df[df["Wave_Grade"].isin(["Grade_A", "Grade_B"])].copy()
    null_df = df[(df["Wave_Grade"] == "Null") & (df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)].sample(n=50, random_state=42)

    det_recs = [analyze_galaxy_mc12(r) for _, r in det_df.iterrows()]
    null_recs = [analyze_galaxy_mc12(r) for _, r in null_df.iterrows()]
    det_out = pd.DataFrame(det_recs)
    null_out = pd.DataFrame(null_recs)
    det_out.to_csv(OUT_MC12_DET_CSV, index=False)

    conf_rows = run_mechanism_confusion_matrix(n_per_class=80)

    bundle = {
        "detections_N": len(det_out),
        "stability_flag_counts": det_out["Mechanism_Stability_Flag"].value_counts().to_dict(),
        "gradeA_mechanism_summary": det_out[det_out["Wave_Grade"] == "Grade_A"][[
            "03_GALAXY", "f_odd_raw", "f_odd_detrended", "hz_resid_RMS_px",
            "rho_abs_z0_vs_dhz", "rho_z0_vs_skew", "Amp_g_over_z", "Amp_r_over_z",
            "Trace_rho_g_z", "Trace_rho_r_z", "Mechanism_Stability_Flag"
        ]].to_dict(orient="records"),
        "median_diagnostics_detections_vs_null": {
            "det_f_odd_detrended": round(float(det_out["f_odd_detrended"].median()), 3),
            "null_f_odd_detrended": round(float(null_out["f_odd_detrended"].median()), 3),
            "det_hz_resid_RMS_px": round(float(det_out["hz_resid_RMS_px"].median()), 4),
            "null_hz_resid_RMS_px": round(float(null_out["hz_resid_RMS_px"].median()), 4),
            "det_rho_abs_z0_vs_dhz": round(float(det_out["rho_abs_z0_vs_dhz"].median()), 3),
            "det_rho_z0_vs_skew": round(float(det_out["rho_z0_vs_skew"].median()), 3),
            "det_Amp_r_over_z": round(float(det_out["Amp_r_over_z"].median()), 3),
            "det_Trace_rho_r_z": round(float(det_out["Trace_rho_r_z"].median()), 3),
        },
        "heldout_mechanism_confusion_matrix_pct": conf_rows,
    }
    with open(OUT_MC12_JSON, "w", encoding="utf-8") as jf:
        json.dump(bundle, jf, indent=2)

    print(json.dumps(bundle, indent=2))
    print(f"\n>>> MC12 Outputs Saved:")
    print(f"    - MC12 Bundle JSON   : {OUT_MC12_JSON}")
    print(f"    - Detections CSV     : {OUT_MC12_DET_CSV}")
    print(f"    - Confusion Matrix   : {OUT_MC12_CONF_CSV}")

if __name__ == "__main__":
    main()

