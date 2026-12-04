import os
import io
import requests
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
import pipeline_config as cfg


def query_vizier_tsv(cat_id, out_cols):
    """Fetches pure TSV from Harvard CfA VizieR mirror using -mime=tsv."""
    endpoint = "https://" + "vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    params = {
        "-source": cat_id,
        "-out": ",".join(out_cols),
        "-out.max": "60000",
        "-oc.form": "dec",
        "-mime": "tsv"
    }
    try:
        r = requests.get(endpoint, params=params, timeout=45)
        if r.status_code == 200 and not r.text.lstrip().startswith("<"):
            lines = [ln for ln in r.text.splitlines() if not ln.startswith("#") and ln.strip()]
            if len(lines) > 3:
                header_cols = [c.strip() for c in next(iter(lines)).split("\t")]
                data_block = "\n".join(lines[3:])
                df_out = pd.read_csv(
                    io.StringIO(data_block),
                    sep="\t",
                    names=header_cols,
                    on_bad_lines="skip",
                    low_memory=False
                )
                print(f"   -> Harvard VizieR fetched {len(df_out)} rows from {cat_id}")
                return df_out
            else:
                print(f"   [Warn] {cat_id} returned {len(lines)} data lines.")
        else:
            snippet = r.text[:100].replace("\n", " ")
            print(f"   [Warn] {cat_id} HTTP {r.status_code}: {snippet}")
    except Exception as e:
        print(f"   [Warn] Query failed for {cat_id}: {e}")
    return pd.DataFrame()


def attach_cf4_and_flags(df):
    """Attaches Cosmicflows-4 distances (via PGC) and informational EGIPS sky-match flags."""
    print("Querying Harvard CfA VizieR (-mime=tsv) for Cosmicflows-4 and EGIPS...")
    cf4 = query_vizier_tsv("J/ApJ/944/94/table2", ["PGC", "DM", "e_DM"])
    egips = query_vizier_tsv(cfg.EGIPS_VIZIER_CAT, ["RAJ2000", "DEJ2000"])

    # 1. Cosmicflows-4 Distance Waterfall (Tier 1: CF4 DM -> Tier 2: HyperLEDA z)
    cf4_dist_map = {}
    if not cf4.empty and "PGC" in cf4.columns:
        cf4["PGC_num"] = pd.to_numeric(cf4["PGC"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        dm_col = next((c for c in ["DM", "DMzp"] if c in cf4.columns), None)
        if dm_col:
            cf4[dm_col] = pd.to_numeric(cf4[dm_col], errors="coerce")
            valid_cf4 = cf4.dropna(subset=["PGC_num", dm_col])
            cf4_dist_map = {
                int(p): float(10.0 ** ((dm - 25.0) / 5.0))
                for p, dm in zip(valid_cf4["PGC_num"], valid_cf4[dm_col])
            }
            print(f"   -> Parsed {len(cf4_dist_map)} valid Cosmicflows-4 PGC distances.")

    dist_mpc, dist_source = [], []
    for _, row in df.iterrows():
        raw_pgc = str(row.get("04_PGC", "")).upper().replace("PGC", "").strip()
        try:
            pgc = int(float(raw_pgc)) if raw_pgc and raw_pgc != "NAN" else -1
        except ValueError:
            pgc = -1
        if pgc in cf4_dist_map:
            dist_mpc.append(round(cf4_dist_map[pgc], 3))
            dist_source.append("CF4")
        else:
            cz = float(row["11_Z_LEDA"]) * cfg.SPEED_OF_LIGHT_KMS
            dist_mpc.append(round(cz / cfg.H0_KMS_MPC, 3))
            dist_source.append("LEDA_Flow")

    df["Dist_Mpc"] = dist_mpc
    df["Dist_Source"] = dist_source
    df["kpc_per_arcsec"] = (df["Dist_Mpc"] * 1000.0) / 206264.806

    # 2. Sky or ID cross-match for informational EGIPS flag
    sga_coords = SkyCoord(ra=df["24_RA"].values * u.deg, dec=df["25_DEC"].values * u.deg)
    for flag_name, ext_df in [("in_EGIPS", egips)]:
        if not ext_df.empty:
            ra_c = next((c for c in ext_df.columns if c.strip().lower() in ["raj2000", "_raj2000", "ra", "24_ra", "ra_deg", "obj_ra"]), None)
            dec_c = next((c for c in ext_df.columns if c.strip().lower() in ["dej2000", "_dej2000", "dec", "25_dec", "dec_deg", "obj_dec"]), None)
            if ra_c and dec_c:
                ext_ra = pd.to_numeric(ext_df[ra_c], errors="coerce")
                ext_dec = pd.to_numeric(ext_df[dec_c], errors="coerce")
                valid = ext_ra.notna() & ext_dec.notna()
                if valid.any():
                    ext_coords = SkyCoord(ra=ext_ra[valid].values * u.deg, dec=ext_dec[valid].values * u.deg)
                    _, d2d, _ = sga_coords.match_to_catalog_sky(ext_coords)
                    df[flag_name] = d2d.arcsec <= cfg.CROSSMATCH_RADIUS_ARCSEC
                    continue
            id_c = next((c for c in ext_df.columns if "SGA" in c.upper() or "PGC" in c.upper()), next(iter(ext_df.columns)))
            ids = set(pd.to_numeric(ext_df[id_c], errors="coerce").dropna().astype(int))
            if "PGC" in str(id_c).upper():
                df[flag_name] = df["03_PGC"].fillna(-1).astype(int).isin(ids)
            else:
                df[flag_name] = df["01_SGA_ID"].fillna(-1).astype(int).isin(ids)
            continue
        df[flag_name] = False

    return df


def main():
    print("==================================================================")
    print("   STAGE 1: RESOLUTION-LIMITED SGA SAMPLE + CF4 + EGIPS           ")
    print("==================================================================\n")

    if not os.path.exists(cfg.SGA_CATALOG_PATH):
        print(f"Error: SGA catalog not found at {cfg.SGA_CATALOG_PATH}")
        return

    os.makedirs(cfg.WORK_DIR, exist_ok=True)
    df = pd.read_csv(cfg.SGA_CATALOG_PATH, sep="|", low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Inclination calculation (Hubble formula with q0 = 0.20)
    q = pd.to_numeric(df["29_BA"], errors="coerce")
    cos2_i = np.clip((q**2 - cfg.INTRINSIC_Q0**2) / (1.0 - cfg.INTRINSIC_Q0**2), 0.0, 1.0)
    df["Calculated_Inclination_deg"] = np.degrees(np.arccos(np.sqrt(cos2_i)))

    # Resolution-limited & geometric cuts
    # Widen initial redshift pre-filter by 20% (~86 Mpc) to rescue peculiar-velocity outflows before final CF4 distance cut
    z_mask = (df["11_Z_LEDA"] > 0) & (df["11_Z_LEDA"] <= 1.20 * cfg.MAX_Z_LEDA)
    inc_mask = df["Calculated_Inclination_deg"] >= cfg.MIN_INCLINATION_DEG
    d25_mask = pd.to_numeric(df["09_D25_LEDA"], errors="coerce") >= cfg.MIN_D25_ARCMIN

    # Exclude confirmed E / S0 early types; retain Sa-Sd, generic 'S', and untyped/NaN disks
    raw_morph = df["07_MORPHTYPE"].fillna("").astype(str).str.strip()
    excl_pat = cfg.EXCLUDED_MORPH_REGEX.replace("^(E|", "^(?:E|")
    is_early_type = raw_morph.str.contains(excl_pat, case=False, regex=True)
    morph_mask = ~is_early_type

    sample = df[z_mask & inc_mask & morph_mask & d25_mask].copy()
    sample = attach_cf4_and_flags(sample)
    sample = sample[sample["Dist_Mpc"] <= cfg.MAX_DIST_MPC].sort_values("01_SGA_ID")

    typed_sp = sample["07_MORPHTYPE"].fillna("").str.contains(r"Sa|Sb|Sc|Sd|Sm", case=False, regex=True).sum()
    untyped_sp = len(sample) - typed_sp

    sample.to_csv(cfg.MASTER_CATALOG_CSV, index=False)
    print(f"\n>>> Master Sample Saved: {len(sample)} edge-on disks (D <= {cfg.MAX_DIST_MPC} Mpc)")
    print(f"    - Typed spirals (Sa-Sm): {typed_sp} | Untyped ('S' / blank): {untyped_sp}")
    print(f"    - Cosmicflows-4 direct distances: {(sample['Dist_Source'] == 'CF4').sum()}")
    print(f"    - Verified in EGIPS: {sample['in_EGIPS'].sum()}")
    print(f"    - Output CSV: {cfg.MASTER_CATALOG_CSV}")


if __name__ == "__main__":
    main()
