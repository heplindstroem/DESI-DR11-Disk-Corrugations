import os
import time
import requests
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from astropy.io import fits
import pipeline_config as cfg

MAX_WORKERS = 2  # Legacy Survey allows 2 concurrent streams without HTTP 429 rate limits


def unpack_mef_cube(master_path, base_name, kind_suffix):
    """Unpacks 3-band (g, r, z) MEF FITS into individual 2D FITS files cleanly."""
    if not os.path.exists(master_path) or os.path.getsize(master_path) < 8000:
        return False, "Empty or missing file"

    try:
        with fits.open(master_path, mode="readonly", memmap=False, ignore_missing_end=True) as hdul:
            primary_hdu = next(iter(hdul))
            hdr = primary_hdu.header.copy()
            arrays = [hdu.data.copy() for hdu in hdul if hdu.data is not None]

        if len(arrays) == 1:
            cube = next(iter(arrays))
            if cube.ndim == 3 and next(iter(cube.shape)) == 3:
                arrays = [cube[i, :, :].copy() for i in range(3)]
            else:
                return False, f"Unexpected 1-HDU shape {cube.shape}"
        elif len(arrays) < 3:
            return False, f"Found {len(arrays)} extensions (expected 3)"

        if "NAXIS3" in hdr:
            del hdr["NAXIS3"]
        hdr["NAXIS"] = 2

        for idx, band in enumerate(cfg.BANDS):
            data_2d = np.squeeze(arrays[idx])
            out_name = f"{base_name}_{band}{kind_suffix}.fits"
            out_path = os.path.join(cfg.FITS_DIR, out_name)
            fits.PrimaryHDU(data=data_2d, header=hdr).writeto(out_path, overwrite=True)

        try:
            os.remove(master_path)
        except PermissionError:
            pass
        return True, "OK"
    except Exception as e:
        if os.path.exists(master_path):
            try:
                os.remove(master_path)
            except Exception:
                pass
        return False, f"Crash: {e}"


def fetch_mef(url, dest_path, retries=4):
    """Downloads raw MEF FITS stream from DESI DR11 viewer with HTTP 429 backoff."""
    msg = "Unknown"
    for attempt in range(1, retries + 1):
        try:
            time.sleep(0.35)  # Polite pacing to prevent HTTP 429
            r = requests.get(url, timeout=(10, 40), headers={"User-Agent": "DESI-Corrugation-Pipeline/2.0"})
            if r.status_code == 200 and len(r.content) > 8000 and not r.content.lstrip().startswith(b"<"):
                with open(dest_path, "wb") as f:
                    f.write(r.content)
                return True, "OK"
            if r.status_code == 429:
                wait_s = 6.0 * attempt
                msg = f"HTTP 429 (backing off {wait_s:.0f}s)"
                time.sleep(wait_s)
                continue
            msg = f"HTTP {r.status_code} ({len(r.content)} B)"
        except Exception as e:
            msg = f"Timeout/Net: {type(e).__name__}"
        if attempt < retries:
            time.sleep(2.0 * attempt)
    if os.path.exists(dest_path):
        try:
            os.remove(dest_path)
        except Exception:
            pass
    return False, msg


def compute_box_and_scale(d25_arcmin):
    """Computes (size_pix, pixscale) covering 1.5*sqrt(2)*D25 without corner clipping."""
    fov_arcsec = float(d25_arcmin) * 60.0 * cfg.FOV_MULTIPLIER
    raw_pix = int(np.ceil(fov_arcsec / cfg.NATIVE_PIXSCALE))
    if raw_pix <= cfg.MAX_CUTOUT_PIX:
        size = max(cfg.MIN_CUTOUT_PIX, raw_pix + (raw_pix % 2))
        return size, cfg.NATIVE_PIXSCALE
    return cfg.MAX_CUTOUT_PIX, round(fov_arcsec / cfg.MAX_CUTOUT_PIX, 5)


def process_target(row_dict):
    """Worker function to download & unpack 1 galaxy (9 FITS layers), skipping cached layers."""
    sid = str(int(row_dict["01_SGA_ID"]))
    name = str(row_dict["02_SGA_GALAXY"])
    ra, dec = float(row_dict["24_RA"]), float(row_dict["25_DEC"])
    d25_arcmin = float(row_dict["09_D25_LEDA"])

    size_px, pixscale = compute_box_and_scale(d25_arcmin)
    base = f"SGA_{sid}"
    bands_str = "".join(cfg.BANDS)

    req_files = [
        os.path.join(cfg.FITS_DIR, f"{base}_{b}{sfx}.fits")
        for b in cfg.BANDS for sfx in ["", "_ivar", "_model"]
    ]
    if all(os.path.exists(p) for p in req_files):
        return {
            "SGA_ID": sid, "name": name, "size_px": size_px, "pixscale": pixscale,
            "status": "ok", "msg": "Cached", "cached": True
        }

    results = {}
    for kind, sfx in [("image", ""), ("invvar", "_ivar"), ("model", "_model")]:
        kind_files = [os.path.join(cfg.FITS_DIR, f"{base}_{b}{sfx}.fits") for b in cfg.BANDS]
        if all(os.path.exists(p) for p in kind_files):
            results[kind] = (True, "Cached")
            continue

        tmp = os.path.join(cfg.FITS_DIR, f"{base}_{kind}_tmp.fits")
        url = (f"{cfg.DESI_CUTOUT_API}?ra={ra}&dec={dec}&pixscale={pixscale}"
               f"&size={size_px}&layer={cfg.DESI_LAYER}&bands={bands_str}&kind={kind}")
        ok_dl, msg_dl = fetch_mef(url, tmp)
        if ok_dl:
            ok_unp, msg_unp = unpack_mef_cube(tmp, base, sfx)
            results[kind] = (ok_unp, msg_unp)
        else:
            results[kind] = (False, msg_dl)

    all_ok = all(next(iter(v)) for v in results.values())
    summary = " | ".join(f"{k}:{v}" for k, v in results.items())
    return {
        "SGA_ID": sid, "name": name, "size_px": size_px, "pixscale": pixscale,
        "status": "ok" if all_ok else "err", "msg": summary, "cached": False
    }


def main():
    print("==================================================================")
    print(f"   STAGE 2: PARALLEL DR11 MEF DOWNLOADER ({MAX_WORKERS} WORKERS)             ")
    print("==================================================================\n")

    if not os.path.exists(cfg.MASTER_CATALOG_CSV):
        print(f"Missing {cfg.MASTER_CATALOG_CSV}. Run step1_build_master_sample.py first.")
        return

    df = pd.read_csv(cfg.MASTER_CATALOG_CSV)
    os.makedirs(cfg.FITS_DIR, exist_ok=True)
    total = len(df)
    tasks = [row.to_dict() for _, row in df.iterrows()]
    log_rows = []
    completed = 0

    print(f"Loaded {total} targets. Launching {MAX_WORKERS} concurrent download streams...\n")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_target, t): t for t in tasks}
        for future in as_completed(futures):
            res = future.result()
            completed += 1
            log_rows.append({
                "SGA_ID": res["SGA_ID"], "size_px": res["size_px"], "pixscale": res["pixscale"],
                "status": res["status"], "msg": res["msg"]
            })
            if not res["cached"] or completed % 25 == 0 or completed == total:
                print(f"[{completed}/{total}] {res['name']} (SGA {res['SGA_ID']}) -> {res['status'].upper()} ({res['msg']})", flush=True)

            if completed % 20 == 0 or completed == total:
                pd.DataFrame(log_rows).to_csv(cfg.DOWNLOAD_LOG_CSV, index=False)

    pd.DataFrame(log_rows).to_csv(cfg.DOWNLOAD_LOG_CSV, index=False)
    ok_count = sum(1 for r in log_rows if r["status"] == "ok")
    print(f"\n>>> Stage 2 Complete ({ok_count}/{total} OK). Log saved to {cfg.DOWNLOAD_LOG_CSV}")


if __name__ == "__main__":
    main()
