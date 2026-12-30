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
from step4_v21_frozen import FROZEN_PARAMS, trace_vertical_wave
from validate_issue1_mc3_mc10 import synthesize_edgeon_cube

ALIGNED_DIR = os.path.join(cfg.WORK_DIR, "aligned_clean_cubes")
BLIND_DIR = os.path.join(cfg.WORK_DIR, "blind_visual_audit")
os.makedirs(BLIND_DIR, exist_ok=True)
IMG_DIR = os.path.join(BLIND_DIR, "panels")
os.makedirs(IMG_DIR, exist_ok=True)

def render_5panel(blind_id, z_img, z_mod, r_in, r_out, r25_px, px_to_kpc, sky_std, out_png):
    """Renders unlabelled 5-panel diagnostic strip (Data, Model, Residual, Mask/Aperture, z0(x) trace)."""
    ny, nx = z_img.shape
    my, mx = ny // 2, nx // 2
    half_x = int(min(mx - 2, max(60, round(1.05 * r25_px))))
    half_y = int(min(my - 2, max(24, round(0.32 * r25_px))))
    sl_y = slice(my - half_y, my + half_y + 1)
    sl_x = slice(mx - half_x, mx + half_x + 1)

    d_crop = z_img[sl_y, sl_x]
    m_crop = z_mod[sl_y, sl_x]
    res_crop = d_crop - m_crop
    mask_crop = np.isnan(d_crop).astype(float)

    vmax = max(5.0 * sky_std, float(np.nanpercentile(d_crop, 99.0)))
    vmin = -1.0 * sky_std
    rmax = max(3.0 * sky_std, float(np.nanpercentile(np.abs(res_crop), 98.5)))

    ext_kpc = [-half_x * px_to_kpc, half_x * px_to_kpc, -half_y * px_to_kpc, half_y * px_to_kpc]
    r_z, z0_z, amp_px, n_ext, wl_px, _, _, _, _, ext_recs = trace_vertical_wave(
        z_img, z_mod, r_in, r_out, r25_px=r25_px, zh_band=FROZEN_PARAMS["zh_band_px"],
        sky_std=sky_std, return_extrema_records=True,
        gal_meta={"sga_id": 0, "gal_name": blind_id, "pixscale": 1.0, "kpc_arcsec": px_to_kpc}
    )

    fig, axes = plt.subplots(1, 5, figsize=(16.5, 2.8), dpi=130)
    plt.subplots_adjust(wspace=0.22, left=0.04, right=0.99, top=0.84, bottom=0.18)

    axes[0].imshow(np.nan_to_num(d_crop, nan=0.0), origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=ext_kpc, aspect="auto")
    axes[0].set_title(f"{blind_id}: z-band Data", fontsize=9, fontweight="bold")

    axes[1].imshow(np.nan_to_num(m_crop, nan=0.0), origin="lower", cmap="magma", vmin=vmin, vmax=vmax, extent=ext_kpc, aspect="auto")
    axes[1].set_title("Tractor Model", fontsize=9)

    axes[2].imshow(np.nan_to_num(res_crop, nan=0.0), origin="lower", cmap="RdBu_r", vmin=-rmax, vmax=rmax, extent=ext_kpc, aspect="auto")
    axes[2].set_title("Residual (Data - Model)", fontsize=9)

    axes[3].imshow(np.nan_to_num(d_crop, nan=0.0), origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax, extent=ext_kpc, aspect="auto")
    axes[3].imshow(np.ma.masked_where(mask_crop < 0.5, mask_crop), origin="lower", cmap="autumn", alpha=0.65, extent=ext_kpc, aspect="auto")
    for sgn in (-1, 1):
        axes[3].axvline(sgn * r_in * px_to_kpc, color="cyan", ls="--", lw=1.0)
        axes[3].axvline(sgn * r_out * px_to_kpc, color="lime", ls=":", lw=1.0)
    axes[3].set_title("Mask & Aperture", fontsize=9)

    ax = axes[4]
    ax.axhline(0.0, color="black", lw=0.8, ls="-")
    thr_kpc = 0.75 * px_to_kpc
    ax.axhline(thr_kpc, color="gray", lw=0.7, ls="--")
    ax.axhline(-thr_kpc, color="gray", lw=0.7, ls="--")
    ax.axvspan(-r_in * px_to_kpc, r_in * px_to_kpc, color="lightgray", alpha=0.45)
    if len(r_z) > 0:
        x_kpc = r_z * px_to_kpc
        z_kpc = z0_z * px_to_kpc
        left_m = x_kpc < 0
        right_m = x_kpc > 0
        ax.plot(x_kpc[left_m], z_kpc[left_m], color="#1f77b4", lw=1.3)
        ax.plot(x_kpc[right_m], z_kpc[right_m], color="#1f77b4", lw=1.3)
        for rec in ext_recs:
            if rec["Counted_Flag"]:
                ax.scatter([rec["x_kpc"]], [rec["z0_kpc"]], color="crimson", s=34, zorder=5)
                ax.text(rec["x_kpc"], rec["z0_kpc"], str(rec["Counted_Index"]), fontsize=7, fontweight="bold", color="darkred", ha="center", va="bottom")
            else:
                ax.scatter([rec["x_kpc"]], [rec["z0_kpc"]], facecolors="none", edgecolors="gray", s=26, zorder=4)
    ax.set_xlim(-r_out * 1.05 * px_to_kpc, r_out * 1.05 * px_to_kpc)
    ylim_kpc = max(1.6 * thr_kpc, 1.35 * amp_px * px_to_kpc)
    ax.set_ylim(-ylim_kpc, ylim_kpc)
    ax.set_title("z0(x) Profile (kpc)", fontsize=9)
    for a in axes:
        a.tick_params(labelsize=7)
        a.set_xlabel("x (kpc)", fontsize=7.5)
    axes[0].set_ylabel("z (kpc)", fontsize=7.5)
    fig.savefig(out_png)
    plt.close(fig)
def main():
    print("==================================================================")
    print("   BLIND VISUAL AUDIT GENERATOR (120 UNLABELLED 5-PANEL STRIPS)   ")
    print("==================================================================\n")
    df = pd.read_csv(cfg.RESULTS_CSV)
    rng = np.random.default_rng(20261217)
    g_a = df[df["Wave_Grade"] == "Grade_A"].copy()
    g_b = df[df["Wave_Grade"] == "Grade_B"].copy()
    g_c = df[df["Wave_Grade"] == "Grade_C"].sample(n=min(12, int((df["Wave_Grade"] == "Grade_C").sum())), random_state=42)
    g_null = df[df["Wave_Grade"] == "Null"].sample(n=40, random_state=42)
    real_pool = pd.concat([g_a, g_b, g_c, g_null], ignore_index=True)

    items = []
    for _, row in real_pool.iterrows():
        items.append({
            "source_type": "real",
            "true_grade": row["Wave_Grade"],
            "sga_id": int(row["01_SGA_ID"]),
            "gal_name": str(row["03_GALAXY"]),
            "bpx": str(row["BPX_Class"]),
            "row": row.to_dict(),
        })

    # Add 20 synthetic injected waves + 20 synthetic smooth nulls as blind calibration controls
    clean_ref = df[(df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)].reset_index(drop=True)
    for k in range(40):
        is_inj = (k < 20)
        ref = clean_ref.iloc[int(rng.integers(0, len(clean_ref)))]
        pixscale = float(ref.get("Pixscale_Used", 0.262))
        d25 = float(ref["09_D25_LEDA"])
        r25_px = (0.5 * d25 * 60.0) / pixscale
        kpc_as = float(ref["kpc_per_arcsec"])
        az_kpc = float(rng.choice([0.10, 0.15, 0.22])) if is_inj else 0.0
        wl_kpc = float(rng.choice([2.5, 4.0, 6.0])) if is_inj else 0.0
        items.append({
            "source_type": "sim_injected" if is_inj else "sim_null",
            "true_grade": "Sim_Injected" if is_inj else "Sim_Null",
            "sga_id": -1000 - k,
            "gal_name": f"Mock_{k:02d}",
            "bpx": "Box" if (k % 2 == 0) else "Other",
            "sim_params": {
                "r25_px": r25_px,
                "hz_px": float(rng.uniform(3.2, 5.5)),
                "snr_z": float(ref["Disk_SNR_z"]),
                "is_bpx": bool(k % 2 == 0),
                "az_px": az_kpc / (pixscale * kpc_as),
                "wl_px": wl_kpc / (pixscale * kpc_as) if is_inj else 40.0,
                "phi": float(rng.uniform(0, 2 * np.pi)),
                "px_to_kpc": pixscale * kpc_as,
                "seed": 88000 + k,
            },
        })

    perm = rng.permutation(len(items))
    key_rows = []
    for idx_b, orig_i in enumerate(perm, 1):
        blind_id = f"BLIND_{idx_b:03d}"
        it = items[int(orig_i)]
        out_png = os.path.join(IMG_DIR, f"{blind_id}.png")
        if it["source_type"] == "real":
            row = it["row"]
            sid = str(int(row["01_SGA_ID"]))
            cube_path = os.path.join(ALIGNED_DIR, f"SGA_{sid}_aligned_cube.fits")
            pixscale = float(row.get("Pixscale_Used", 0.262))
            px_to_kpc = pixscale * float(row["kpc_per_arcsec"])
            r25_px = (0.5 * float(row["09_D25_LEDA"]) * 60.0) / pixscale
            with fits.open(cube_path, memmap=False) as hdul:
                layers = {h.name.strip().upper(): h.data.astype(float) for h in hdul if h.data is not None and h.name}
            z_img, z_mod = layers["Z"], layers["Z_MODEL"]
            _, _, z_sky = sigma_clipped_stats(np.nan_to_num(z_img, nan=0.0), sigma=3.0, maxiters=5)
            z_sky = max(float(z_sky), 1e-5)
            render_5panel(blind_id, z_img, z_mod, 0.36 * r25_px, 0.80 * r25_px, r25_px, px_to_kpc, z_sky, out_png)
        else:
            sp = it["sim_params"]
            z_img, z_mod, z_sky = synthesize_edgeon_cube(
                sp["r25_px"], sp["hz_px"], sp["snr_z"], is_bpx=sp["is_bpx"],
                az_true_px=sp["az_px"], wl_true_px=sp["wl_px"], phi=sp["phi"], seed=sp["seed"]
            )
            render_5panel(blind_id, z_img, z_mod, 0.36 * sp["r25_px"], 0.80 * sp["r25_px"], sp["r25_px"], sp["px_to_kpc"], z_sky, out_png)

        key_rows.append({
            "Blind_ID": blind_id,
            "Source_Type": it["source_type"],
            "True_Grade": it["true_grade"],
            "01_SGA_ID": it["sga_id"],
            "03_GALAXY": it["gal_name"],
            "BPX_Class": it["bpx"],
        })
        if idx_b % 20 == 0 or idx_b == len(perm):
            print(f"   -> Rendered {idx_b}/{len(perm)} unlabelled panels...", flush=True)

    key_csv = os.path.join(BLIND_DIR, "blind_key_secret.csv")
    pd.DataFrame(key_rows).to_csv(key_csv, index=False)

    html_path = os.path.join(BLIND_DIR, "blind_review_120.html")
    cards_html = []
    for kr in key_rows:
        bid = kr["Blind_ID"]
        cards_html.append(f"""
        <div class="card" id="card_{bid}">
          <div class="hdr"><b>{bid}</b> &nbsp;|&nbsp;
            <label><input type="radio" name="{bid}" value="1_Coherent_Wave"> 1: Coherent multi-crest wave</label> &nbsp;
            <label><input type="radio" name="{bid}" value="2_Possible_Wave"> 2: Possible / marginal</label> &nbsp;
            <label><input type="radio" name="{bid}" value="3_No_Wave"> 3: Flat / no wave</label> &nbsp;
            <label><input type="radio" name="{bid}" value="4_Artefact"> 4: Artefact / mask / edge</label>
          </div>
          <img src="panels/{bid}.png" style="width:100%;max-width:1350px;">
        </div>""")

    html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Blind Visual Audit (N=120)</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 18px; background: #f7f8fa; }}
.card {{ background: #fff; border: 1px solid #ccc; padding: 10px; margin-bottom: 14px; border-radius: 6px; }}
.hdr {{ margin-bottom: 6px; font-size: 14px; }}
button {{ padding: 10px 18px; font-size: 15px; background: #1a56db; color: #fff; border: none; border-radius: 5px; cursor: pointer; }}
</style>
<script>
function exportScores() {{
  let rows = ["Blind_ID,Visual_Score"];
  for (let i = 1; i <= 120; i++) {{
    let bid = "BLIND_" + String(i).padStart(3, "0");
    let sel = document.querySelector('input[name="' + bid + '"]:checked');
    rows.push(bid + "," + (sel ? sel.value : "UNSCORED"));
  }}
  let blob = new Blob([rows.join("\\n")], {{type: "text/csv"}});
  let a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "blind_visual_scores.csv";
  a.click();
}}
</script></head><body>
<h2>Blind Visual Audit (N = 120 Unlabelled Targets: Grade_A/B/C/Null + Synthetic Mocks)</h2>
<p>Score each strip purely on visual morphology (1 = Coherent multi-crest wave; 2 = Possible; 3 = Flat/No wave; 4 = Artefact/Mask/Edge), then click <b>Download CSV</b>.</p>
<button onclick="exportScores()">Download blind_visual_scores.csv</button><br><br>
{''.join(cards_html)}
<br><button onclick="exportScores()">Download blind_visual_scores.csv</button>
</body></html>"""

    with open(html_path, "w", encoding="utf-8") as hf:
        hf.write(html_doc)

    print(f"\n>>> Blind Visual Audit Ready!")
    print(f"    - Open in browser : {html_path}")
    print(f"    - Secret Key CSV  : {key_csv}")

if __name__ == "__main__":
    main()

