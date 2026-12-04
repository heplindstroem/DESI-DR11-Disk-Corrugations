import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks

BASE_DIR = r"D:\AstWarp\ExternalGalaxyCorrugation"
SGA_DAT = r"C:\AST2024\SGA\SGA-2020_V03A.dat"
RESULTS_CSV = os.path.join(BASE_DIR, "data", "sga_8methods_results.csv")
ALIGNED_DIR = os.path.join(BASE_DIR, "data", "aligned_clean_cubes")
OUT_PDF = os.path.join(BASE_DIR, "tex", "img", "figC1_gradeA_examples.pdf")

TARGET_IDS = list((467159, 1253335, 1137093, 509811))
THRESH_3MAD_PX = 0.724


def load_common_names(dat_path):
    sga_map = {}
    if not os.path.exists(dat_path):
        return sga_map
    with open(dat_path, "r", encoding="utf-8", errors="replace") as f:
        header = [c.strip() for c in f.readline().strip().split("|")]
        if "01_SGA_ID" not in header or "03_GALAXY" not in header:
            return sga_map
        id_idx = header.index("01_SGA_ID")
        gal_idx = header.index("03_GALAXY")
        for line in f:
            parts = line.split("|")
            if len(parts) > max(id_idx, gal_idx):
                sid = parts[id_idx].strip()
                if sid.isdigit():
                    sga_map[int(sid)] = parts[gal_idx].strip()
    return sga_map


def nan_gaussian(img, sigma=1.2):
    mask = np.isnan(img)
    if not np.any(mask):
        return gaussian_filter(img, sigma=sigma)
    filled = np.where(mask, 0.0, img)
    weights = np.where(mask, 0.0, 1.0)
    sw = gaussian_filter(weights, sigma=sigma)
    return np.where(sw > 0.1, gaussian_filter(filled, sigma=sigma) / np.maximum(sw, 1e-8), np.nan)


def extract_galaxy_panel_data(row):
    sga_id = int(row["01_SGA_ID"])
    cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sga_id}_aligned_cube.fits")
    pixscale = float(row.get("Pixscale_Used", 0.262))
    kpc_arcsec = float(row["kpc_per_arcsec"])
    kpc_per_px = pixscale * kpc_arcsec
    d25 = float(row["09_D25_LEDA"])
    r25_px = (0.5 * d25 * 60.0) / pixscale
    bpx_class = str(row.get("BPX_Class", "Other"))
    r_in_px = (0.36 * r25_px) if bpx_class in ("Box", "Peanut", "X-shaped") else (0.15 * r25_px)
    r_out_px = 0.85 * r25_px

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

    z_img, z_mod = layers["Z"], layers["Z_MODEL"]
    smooth_data = nan_gaussian(z_img, sigma=1.2)
    ny, nx = smooth_data.shape
    my, mx = ny // 2, nx // 2
    zh = min(8, my - 2)
    zc = np.arange(-zh, zh + 1, dtype=float)
    _, _, sky_std = sigma_clipped_stats(smooth_data[np.isfinite(smooth_data)], sigma=3.0, maxiters=5)
    sky_floor = 1.5 * max(float(sky_std), 1e-7)

    r_cols, z0_vals = [], []
    max_dx = min(int(r_out_px), mx - 3)
    min_dx = max(3, int(r_in_px))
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

        mod_col = z_mod[my - zh:my + zh + 1, mx + dx]
        mod_pos = np.clip(np.nan_to_num(mod_col, nan=0.0) - sky_floor, 0.0, None)
        tot_mod = float(np.sum(mod_pos))
        z_model = float(np.sum(zc * mod_pos) / tot_mod) if tot_mod > 0 else 0.0

        r_cols.append(dx)
        z0_vals.append(z_data - z_model)

    r_arr = np.array(r_cols, dtype=float)
    z0_psf = gaussian_filter(np.array(z0_vals, dtype=float), sigma=1.5)
    s_p, i_p = np.polyfit(r_arr, z0_psf, 1)
    z0_detrend = z0_psf - (s_p * r_arr + i_p)

    sigma_r = max(1.8, 0.025 * r25_px)
    min_dist = max(5, int(round(0.06 * r25_px)))
    z0_macro = gaussian_filter(z0_detrend, sigma=sigma_r)
    peaks, _ = find_peaks(np.abs(z0_macro), prominence=0.45 * THRESH_3MAD_PX, distance=min_dist)

    half_x = min(mx, int(1.05 * r25_px))
    half_y = min(my, max(16, int(0.18 * r25_px)))
    cutout = z_img[my - half_y:my + half_y + 1, mx - half_x:mx + half_x + 1]
    ext_kpc = [-half_x * kpc_per_px, half_x * kpc_per_px, -half_y * kpc_per_px, half_y * kpc_per_px]

    return {
        "cutout": cutout,
        "extent": ext_kpc,
        "r_kpc": r_arr * kpc_per_px,
        "z0_kpc": z0_detrend * kpc_per_px,
        "r_in_kpc": r_in_px * kpc_per_px,
        "thresh_kpc": THRESH_3MAD_PX * kpc_per_px,
        "peaks": peaks,
    }


def main():
    sga_map = load_common_names(SGA_DAT)
    df = pd.read_csv(RESULTS_CSV)
    fig, axes = plt.subplots(len(TARGET_IDS), 2, figsize=(13.5, 11.2))
    fig.subplots_adjust(top=0.95, bottom=0.05, left=0.06, right=0.98, hspace=0.38, wspace=0.22)

    for idx_row, sga_id in enumerate(TARGET_IDS):
        sub = df[df["01_SGA_ID"] == sga_id]
        row = sub.to_dict(orient="records").pop(0)
        pdata = extract_galaxy_panel_data(row)
        cname = sga_map.get(sga_id, "")
        label_gal = f"{row['02_SGA_GALAXY']} ({cname})" if cname and cname != row["02_SGA_GALAXY"] else row["02_SGA_GALAXY"]

        ax_img = axes.flat.__getitem__(2 * idx_row)
        ax_wav = axes.flat.__getitem__(2 * idx_row + 1)

        cut = pdata["cutout"]
        finite_vals = cut[np.isfinite(cut)]
        vmin = float(np.percentile(finite_vals, 5))
        vmax = float(np.percentile(finite_vals, 99.4))
        disp = np.arcsinh(np.clip((cut - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0) * 10.0)
        cmap = plt.get_cmap("magma").copy()
        cmap.set_bad(color="#1a1a1a")

        ax_img.imshow(disp, origin="lower", extent=pdata["extent"], cmap=cmap, aspect="auto")
        for side_mask in (pdata["r_kpc"] < 0, pdata["r_kpc"] > 0):
            ax_img.plot(
                pdata["r_kpc"][side_mask],
                pdata["z0_kpc"][side_mask],
                color="cyan", lw=1.5,
                label=r"Midplane Trace $z_0(R)$ (1$\times$)" if np.all(pdata["r_kpc"][side_mask] < 0) else None
            )
        ax_img.axvspan(-pdata["r_in_kpc"], pdata["r_in_kpc"], color="white", alpha=0.14, label=r"Bulge Mask ($R < R_{\mathrm{in}}$)")
        ax_img.axhline(0.0, color="white", ls=":", lw=0.7, alpha=0.7)
        ax_img.set_ylabel("z [kpc]", fontsize=8.5)
        if idx_row == len(TARGET_IDS) - 1:
            ax_img.set_xlabel("Major Axis R [kpc]", fontsize=9)
        title_left = (
            f"{label_gal} | D={row['Dist_Mpc']:.1f} Mpc | "
            f"BPX={row['BPX_Class']} | N_comp={int(row['M6_Companions_100kpc'])}"
        )
        ax_img.set_title(title_left, fontsize=8.8, fontweight="bold")
        if idx_row == 0:
            ax_img.legend(loc="upper right", fontsize=7.5, facecolor="white", framealpha=0.88)

        r_kpc = pdata["r_kpc"]
        z0_kpc = pdata["z0_kpc"]
        pks = pdata["peaks"]
        for side_mask in (r_kpc < 0, r_kpc > 0):
            ax_wav.plot(
                r_kpc[side_mask], z0_kpc[side_mask], color="navy", lw=1.6,
                label=r"Detrended $z_0(R)$" if np.all(r_kpc[side_mask] < 0) else None
            )
        if len(pks) > 0:
            ax_wav.scatter(r_kpc[pks], z0_kpc[pks], color="crimson", s=26, zorder=5, label=f"Validated Extrema ($N_{{\\mathrm{{crests}}}}={int(row['M7_Coherent_Crests'])}$)")
        th = pdata["thresh_kpc"]
        ax_wav.axhspan(-th, th, color="gray", alpha=0.18, label=r"$\pm 3\sigma_{\mathrm{MAD}}$ Floor")
        ax_wav.axvspan(-pdata["r_in_kpc"], pdata["r_in_kpc"], color="orange", alpha=0.12)
        ax_wav.axhline(0.0, color="k", ls=":", lw=0.8)
        ymax = max(1.45 * th, 1.25 * float(np.max(np.abs(z0_kpc))))
        ax_wav.set_ylim(-ymax, ymax)
        ax_wav.set_ylabel(r"$z_0(R)$ [kpc]", fontsize=8.5)
        if idx_row == len(TARGET_IDS) - 1:
            ax_wav.set_xlabel("Major Axis R [kpc]", fontsize=9)
        title_right = (
            f"$A_z = {row['M7_Tractor_Amp_kpc']:.3f} \\pm {row['M7_Amp_Err_kpc']:.3f}$ kpc | "
            f"$\\lambda = {row['M7_Wavelength_kpc']:.2f}$ kpc | SNR $= {row['M7_Wave_SNR']:.1f}\\sigma$"
        )
        ax_wav.set_title(title_right, fontsize=8.8, fontweight="bold")
        ax_wav.grid(True, alpha=0.25)
        if idx_row == 0:
            ax_wav.legend(loc="upper right", fontsize=7.5, facecolor="white", framealpha=0.88)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"Saved polished 1x Appendix C figure to: {OUT_PDF}")


if __name__ == "__main__":
    main()
