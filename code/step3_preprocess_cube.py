"""
Step 3: Astrometric Alignment, Fourier-Laguerre PA, Star Masking, BPX Bulge
Classification, Automated Quality Control (Step3_QC_Flag), and Method 6 Isolation.

Automated Step 3 Quality-Control (Step3_QC_Flag) Guards:
  - OK            : Passes all five automated image & alignment checks (plus SNR_z >= 10 in Step 4).
  - LOW_SNR       : Outer-disk z-band median signal-to-noise Disk_SNR_z < 5.0.
  - STAR_ON_DISK  : >25% of inner spine aperture masked by foreground stars (Spine_Masked_Frac > 0.25).
  - PA_FALLBACK   : 2D Fourier-Laguerre PA exceeds |Delta_PA| > 3.5 deg guard; reverts to SGA 28_PA.
  - EDGE_CLIP     : Outer disk (0.85 * R25) reaches within 5 px of the 1024x1024 cutout edge.
  - LARGE_SHIFT   : Dust-transparent z-band nuclear centroid shifts by >8.0 px from catalog center.
"""
import os
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.ndimage import shift, rotate, median_filter, gaussian_filter, binary_dilation
from scipy.signal import find_peaks
import pipeline_config as cfg

ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")


def nan_gaussian_filter(img, sigma=1.2):
    """Gaussian-smooths a 2D image containing NaNs without spreading NaNs."""
    nan_mask = np.isnan(img)
    if not np.any(nan_mask):
        return gaussian_filter(img, sigma=sigma)
    filled = np.where(nan_mask, 0.0, img)
    weights = np.where(nan_mask, 0.0, 1.0)
    sw = gaussian_filter(weights, sigma=sigma)
    return np.where(sw > 0.1, gaussian_filter(filled, sigma=sigma) / np.maximum(sw, 1e-8), np.nan)


def refine_nuclear_center_z(z_img, box_rad=12):
    """Iterative sigma-clipped flux-weighted nuclear centroid on dust-free z-band."""
    ny, nx = z_img.shape
    cx, cy = nx / 2.0, ny / 2.0
    clean = np.nan_to_num(z_img, nan=0.0)
    for _ in range(5):
        x0, x1 = max(0, int(cx - box_rad)), min(nx, int(cx + box_rad + 1))
        y0, y1 = max(0, int(cy - box_rad)), min(ny, int(cy + box_rad + 1))
        sub = clean[y0:y1, x0:x1]
        if sub.size == 0 or np.max(sub) <= 0:
            break
        w = np.clip(sub - np.percentile(sub, 50), 0, None) ** 2
        if np.sum(w) <= 0:
            break
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ncx, ncy = np.sum(xx * w) / np.sum(w), np.sum(yy * w) / np.sum(w)
        if np.hypot(ncx - cx, ncy - cy) < 0.05:
            cx, cy = ncx, ncy
            break
        cx, cy = ncx, ncy
    return cx, cy


def estimate_pa_fourier_laguerre(z_centered, r25_pix, pa_catalog):
    """
    Estimates principal disk Position Angle (PA, East of North) via 2D
    Fourier-Laguerre (m=2 quadrupole) projection on the centered z-band spine,
    using L_0^(0)(r/h_R) * exp(-r/h_R) radial weighting and a 3.5-deg sanity guard.
    Returns (pa_used, raw_diff_deg, pa_fallback_flag).
    """
    _, _, sky_std = sigma_clipped_stats(z_centered, sigma=3.0, maxiters=5)
    flux = np.clip(np.nan_to_num(z_centered, nan=0.0) - 5.0 * float(sky_std), 0.0, None)
    ny, nx = flux.shape
    cy, cx = ny / 2.0, nx / 2.0
    yy, xx = np.indices(flux.shape)
    dx = xx - cx
    dy = yy - cy
    r = np.hypot(dx, dy)

    h_r = max(5.0, 0.25 * r25_pix)
    valid = (r >= 3.0) & (r <= min(0.75 * r25_pix, min(cx, cy) - 2.0)) & (flux > 0)
    if np.sum(valid) < 25:
        return round(float(pa_catalog), 3), 0.0, True

    r_v = r[valid]
    f_v = flux[valid]
    w_lag = np.exp(-r_v / h_r)

    phi_img = np.arctan2(dy[valid], dx[valid])
    c2 = np.sum(f_v * w_lag * np.cos(2.0 * phi_img))
    s2 = np.sum(f_v * w_lag * np.sin(2.0 * phi_img))
    if np.hypot(c2, s2) <= 0:
        return round(float(pa_catalog), 3), 0.0, True

    phi_major = 0.5 * np.arctan2(s2, c2)
    pa_fl = (np.degrees(phi_major) + 90.0) % 180.0

    diff = ((pa_fl - (pa_catalog % 180.0) + 90.0) % 180.0) - 90.0
    if abs(diff) > 3.5:
        return round(float(pa_catalog), 3), round(float(abs(diff)), 3), True

    pa_refined = (pa_catalog + diff) % 360.0
    return round(float(pa_refined), 3), round(float(abs(diff)), 3), False


def build_star_companion_mask(z_aligned, r25_pix):
    """Surgical PSF star + halo + off-plane companion mask protecting inner disk spine."""
    _, _, sky_std = sigma_clipped_stats(z_aligned, sigma=3.0, maxiters=5)
    sky_std = max(float(sky_std), 1e-4)
    ny, nx = z_aligned.shape
    my, mx = ny // 2, nx // 2
    yy, xx = np.ogrid[:ny, :nx]

    disk_bg = median_filter(np.nan_to_num(z_aligned, nan=0.0), size=15)
    resid = np.nan_to_num(z_aligned, nan=0.0) - disk_bg

    inner_protect = ((np.abs(xx - mx) < max(10, int(0.38 * r25_pix))) &
                     (np.abs(yy - my) < 5))
    star_cores = ((resid > 10.0 * sky_std) &
                  (resid > 0.60 * np.maximum(disk_bg, sky_std)) &
                  (~inner_protect))
    off_plane = np.abs(yy - my) > max(10, int(0.16 * r25_pix))
    companions = (disk_bg > 8.0 * sky_std) & off_plane

    return binary_dilation(star_cores | companions, iterations=4)
def classify_bpx_and_disk(z_clean, r25_pix):
    """Two-tier morphological classification: BPX_Class + Disk_Morph."""
    smooth = nan_gaussian_filter(z_clean, sigma=1.2)
    _, _, sky_std = sigma_clipped_stats(np.nan_to_num(smooth, nan=0.0), sigma=3.0, maxiters=5)
    sky_std = max(float(sky_std), 1e-5)
    ny, nx = smooth.shape
    my, mx = ny // 2, nx // 2

    rb0 = max(3, int(0.12 * r25_pix))
    rb1 = max(rb0 + 4, int(0.36 * r25_pix))
    zh_in = max(8, int(0.18 * r25_pix))
    log_sb = np.log10(np.clip(smooth / sky_std, 1.0, None))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        l_sl = np.nanmean(log_sb[my - zh_in:my + zh_in + 1, mx - rb1:mx - rb0], axis=1)
        r_sl = np.nanmean(log_sb[my - zh_in:my + zh_in + 1, mx + rb0:mx + rb1], axis=1)
        v_prof = np.nan_to_num(np.nanmean(np.vstack([l_sl, r_sl]), axis=0), nan=0.0)
        peaks, _ = find_peaks(v_prof, prominence=0.008)

        tl = log_sb[my + 1:my + zh_in + 1, mx - rb1:mx - rb0]
        bl = log_sb[my - zh_in:my, mx - rb1:mx - rb0][::-1, :]
        tr = log_sb[my + 1:my + zh_in + 1, mx + rb0:mx + rb1][:, ::-1]
        br = log_sb[my - zh_in:my, mx + rb0:mx + rb1][::-1, ::-1]
        h = min(tl.shape[0], bl.shape[0], tr.shape[0], br.shape[0])
        w = min(tl.shape[1], bl.shape[1], tr.shape[1], br.shape[1])
        quad = np.nanmean(np.stack([tl[:h, :w], bl[:h, :w], tr[:h, :w], br[:h, :w]]), axis=0)
        q_asym = float(np.nanstd(tl[:h, :w] - quad) / (np.nanmean(quad) + 1e-8))

        z_idx = np.abs(np.arange(len(v_prof)) - zh_in)
        z_lo, z_hi = max(4, int(0.08 * r25_pix)), max(6, int(0.16 * r25_pix))
        sh_mask = (z_idx >= z_lo) & (z_idx <= min(z_hi, zh_in))
        sh_rat = float(np.nanmean(v_prof[sh_mask]) / (np.nanmax(v_prof) + 1e-8)) if np.any(sh_mask) else 0.0

    if len(peaks) >= 2 and q_asym < 0.32:
        bpx = "X-shaped" if (np.max(peaks) - np.min(peaks)) >= 6 else "Peanut"
    elif sh_rat > 0.72 and q_asym < 0.32:
        bpx = "Box"
    else:
        bpx = "Other"

    # Outer disk vertical wave trace (0.36 to 0.80 * R25)
    r_in, r_out = rb1, max(rb1 + 10, int(0.80 * r25_pix))
    zh_out = max(5, int(0.08 * r25_pix))
    zc = np.arange(-zh_out, zh_out + 1, dtype=float)
    r_g, z0_t = [], []
    max_dx = min(r_out, mx - 3)
    for dx in range(-max_dx, max_dx + 1):
        if abs(dx) < r_in:
            continue
        col = np.clip(smooth[my - zh_out:my + zh_out + 1, mx + dx] - 3.0 * sky_std, 0, None)
        tot = np.nansum(col)
        if tot > 0:
            r_g.append(dx)
            z0_t.append(np.nansum(zc * col) / tot)

    if len(r_g) < 6:
        return bpx, "Flat", 0.0, 0

    r_g, z0_t = np.array(r_g), gaussian_filter(np.array(z0_t), sigma=1.5)
    pks, _ = find_peaks(z0_t, prominence=0.20)
    trs, _ = find_peaks(-z0_t, prominence=0.20)
    extrema = len(pks) + len(trs)
    z0_amp = float(np.percentile(np.abs(z0_t), 95))
    slope, _ = np.polyfit(r_g, z0_t, 1)
    tilt = float(abs(slope) * (max_dx - r_in))

    if extrema >= 3 and z0_amp >= 0.65:
        morph = "Corrugated"
    elif tilt >= 0.65 or z0_amp >= 0.75:
        morph = "Warped"
    else:
        morph = "Flat"
    return bpx, morph, round(z0_amp, 3), int(extrema)
def process_single_cube(args):
    """Centers, refines PA via Fourier-Laguerre, aligns, masks, classifies, and logs QC."""
    row_dict, pixscale = args
    sid = str(int(row_dict["01_SGA_ID"]))
    pa_cat = float(row_dict["28_PA"]) if pd.notna(row_dict["28_PA"]) else 0.0
    d25 = float(row_dict["09_D25_LEDA"])
    r25_px = (0.5 * d25 * 60.0) / pixscale

    z_path = os.path.join(cfg.FITS_DIR, f"SGA_{sid}_z.fits")
    if not os.path.exists(z_path):
        return None

    with fits.open(z_path, memmap=False) as hdul:
        primary_hdu = next(iter(hdul))
        z_raw = primary_hdu.data.astype(float)
        hdr = primary_hdu.header.copy()

    cx, cy = refine_nuclear_center_z(z_raw)
    ny, nx = z_raw.shape
    dy, dx = (ny / 2.0) - cy, (nx / 2.0) - cx

    z_centered = shift(np.nan_to_num(z_raw, nan=0.0), shift=(dy, dx), order=3, mode="nearest")
    pa_fl, pa_diff, pa_fallback = estimate_pa_fourier_laguerre(z_centered, r25_px, pa_cat)
    rot_angle = pa_fl - 90.0

    def align_arr(arr):
        s = shift(np.nan_to_num(arr, nan=0.0), shift=(dy, dx), order=3, mode="nearest")
        return rotate(s, angle=rot_angle, reshape=False, order=3)

    z_aligned = rotate(z_centered, angle=rot_angle, reshape=False, order=3)
    star_mask = build_star_companion_mask(z_aligned, r25_px)
    z_clean = np.where(star_mask, np.nan, z_aligned)
    bpx, morph, z0_amp_px, extrema = classify_bpx_and_disk(z_clean, r25_px)

    # Cutout quality & uncertainty indicators for Step 4 grading
    _, _, sky_std = sigma_clipped_stats(np.nan_to_num(z_aligned, nan=0.0), sigma=3.0, maxiters=5)
    sky_std = max(float(sky_std), 1e-4)
    my, mx = ny // 2, nx // 2
    r_lim = min(int(0.85 * r25_px), mx - 2)
    zh_lim = min(6, my - 2)

    spine_box = z_clean[my - zh_lim:my + zh_lim + 1, mx - r_lim:mx + r_lim + 1]
    spine_masked_frac = float(np.mean(np.isnan(spine_box))) if spine_box.size > 0 else 1.0
    disk_snr_z = float(np.nanmedian(spine_box) / sky_std) if np.any(np.isfinite(spine_box)) else 0.0
    edge_clipped = bool((0.85 * r25_px) > (mx - 5))

    warns = []
    if disk_snr_z < 5.0:
        warns.append("LOW_SNR")
    if spine_masked_frac > 0.25:
        warns.append("STAR_ON_DISK")
    if pa_fallback:
        warns.append("PA_FALLBACK")
    if edge_clipped:
        warns.append("EDGE_CLIP")
    if np.hypot(dx, dy) > 8.0:
        warns.append("LARGE_SHIFT")
    qc_flag = "OK" if not warns else "WARN:" + "+".join(warns)

    hdul_out = fits.HDUList([fits.PrimaryHDU(header=hdr)])
    for kind in ["", "_ivar", "_model"]:
        for b in cfg.BANDS:
            fpath = os.path.join(cfg.FITS_DIR, f"SGA_{sid}_{b}{kind}.fits")
            if os.path.exists(fpath):
                with fits.open(fpath, memmap=False) as h_in:
                    in_hdu = next(iter(h_in))
                    al = align_arr(in_hdu.data.astype(float))
                    al[star_mask] = np.nan
                    ext_name = f"{b.upper()}{kind.upper()}"
                    hdul_out.append(fits.ImageHDU(data=al.astype(np.float32), name=ext_name))

    out_cube = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
    hdul_out.writeto(out_cube, overwrite=True)

    z0_amp_kpc = z0_amp_px * pixscale * float(row_dict["kpc_per_arcsec"])
    return {
        "01_SGA_ID": int(sid),
        "Pixscale_Used": pixscale,
        "PA_Catalog": round(pa_cat, 3),
        "PA_FourierLaguerre": pa_fl,
        "PA_Diff_deg": pa_diff,
        "PA_Fallback_Flag": pa_fallback,
        "Center_Shift_px": round(float(np.hypot(dx, dy)), 3),
        "Masked_Frac": round(float(np.mean(star_mask)), 4),
        "Spine_Masked_Frac": round(spine_masked_frac, 4),
        "Disk_SNR_z": round(disk_snr_z, 2),
        "Edge_Clipped_Flag": edge_clipped,
        "Step3_QC_Flag": qc_flag,
        "BPX_Class": bpx,
        "Disk_Morph": morph,
        "Outer_Extrema": extrema,
        "Outer_z0_Amp_px": z0_amp_px,
        "Outer_z0_Amp_kpc": round(z0_amp_kpc, 4)
    }


def compute_method6_environment(sample_df, full_sga_df):
    """Method 6: Live 3D cylindrical companion search (R_proj <= 100 kpc, |dv| <= 500 km/s)."""
    print("Running Method 6: 3D Spectroscopic Environment Isolation...")
    valid_env = full_sga_df[(full_sga_df["11_Z_LEDA"] > 0) & (full_sga_df["11_Z_LEDA"] <= 0.025)].copy()
    env_coords = SkyCoord(ra=valid_env["24_RA"].values * u.deg, dec=valid_env["25_DEC"].values * u.deg)

    comp_counts, min_sep_kpc, min_dv_kms, closest_ids = [], [], [], []
    for _, row in sample_df.iterrows():
        sid = int(row["01_SGA_ID"])
        c_target = SkyCoord(ra=float(row["24_RA"]) * u.deg, dec=float(row["25_DEC"]) * u.deg)
        cz_t = float(row["11_Z_LEDA"]) * cfg.SPEED_OF_LIGHT_KMS
        kpc_arcsec = float(row["kpc_per_arcsec"])

        sep_arcsec = c_target.separation(env_coords).arcsec
        sep_kpc = sep_arcsec * kpc_arcsec
        dv = np.abs(valid_env["11_Z_LEDA"].values * cfg.SPEED_OF_LIGHT_KMS - cz_t)

        mask = (valid_env["01_SGA_ID"].values != sid) & (sep_kpc <= 100.0) & (dv <= 500.0)
        comp_counts.append(int(np.sum(mask)))
        if np.any(mask):
            sub_sep = sep_kpc[mask]
            sub_dv = dv[mask]
            sub_ids = valid_env["01_SGA_ID"].values[mask]
            best = int(np.argmin(sub_sep))
            min_sep_kpc.append(round(float(sub_sep[best]), 2))
            min_dv_kms.append(round(float(sub_dv[best]), 1))
            closest_ids.append(int(sub_ids[best]))
        else:
            min_sep_kpc.append(np.nan)
            min_dv_kms.append(np.nan)
            closest_ids.append(pd.NA)

    sample_df["M6_Companions_100kpc"] = comp_counts
    sample_df["M6_Closest_Companion_ID"] = closest_ids
    sample_df["M6_Closest_Sep_kpc"] = min_sep_kpc
    sample_df["M6_Closest_DeltaV_kms"] = min_dv_kms
    return sample_df


def main():
    print("==================================================================")
    print("   STAGE 3: FOURIER-LAGUERRE PA, STAR MASKING & QC INDICATORS     ")
    print("==================================================================\n")

    df = pd.read_csv(cfg.MASTER_CATALOG_CSV)
    log_df = pd.read_csv(cfg.DOWNLOAD_LOG_CSV) if os.path.exists(cfg.DOWNLOAD_LOG_CSV) else pd.DataFrame()
    scale_map = dict(zip(log_df["SGA_ID"].astype(str), log_df["pixscale"])) if not log_df.empty else {}

    os.makedirs(ALIGNED_DIR, exist_ok=True)
    tasks = [(row.to_dict(), float(scale_map.get(str(int(row["01_SGA_ID"])), cfg.NATIVE_PIXSCALE)))
             for _, row in df.iterrows()]

    print(f"Processing {len(tasks)} DR11 galaxy cubes across {cpu_count()} CPU cores...")
    results = []
    checked = 0
    total_tasks = len(tasks)
    with Pool(processes=cpu_count()) as pool:
        for res in pool.imap_unordered(process_single_cube, tasks, chunksize=8):
            checked += 1
            if res is not None:
                results.append(res)
            if checked % 50 == 0 or checked == total_tasks:
                print(f"   -> Checked {checked}/{total_tasks} targets | Aligned & QC-logged cubes: {len(results)}", flush=True)

    morph_df = pd.DataFrame(results)
    merged = pd.merge(df, morph_df, on="01_SGA_ID", how="inner")

    full_sga = pd.read_csv(cfg.SGA_CATALOG_PATH, sep="|", low_memory=False)
    merged = compute_method6_environment(merged, full_sga)

    out_csv = os.path.join(cfg.WORK_DIR, "sga_preprocessed_master.csv")
    merged.to_csv(out_csv, index=False)

    qc_ok = (merged["Step3_QC_Flag"] == "OK").sum()
    pa_fb = merged["PA_Fallback_Flag"].sum()
    print(f"\n>>> Stage 3 Complete! Saved {len(merged)} aligned cubes & metadata to:\n    {out_csv}")
    print(f"    - QC Clean ('OK'): {qc_ok} / {len(merged)} | PA Guard Fallbacks (>3.5 deg): {pa_fb}")


if __name__ == "__main__":
    main()
