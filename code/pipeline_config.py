import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "data"))

# Input Reference Catalogs (update paths if regenerating Step 1 from raw catalogs)
SGA_FITS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalog"))
CF4_TABLE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalog"))
EGIPS_CSV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalog"))

# Production Pipeline CSV Products
MASTER_CATALOG_CSV = os.path.join(WORK_DIR, "sga_master_sample.csv")
PREPROC_CATALOG_CSV = os.path.join(WORK_DIR, "sga_preprocessed_master.csv")
RESULTS_CSV = os.path.join(WORK_DIR, "sga_8methods_results.csv")
CDS_CATALOG_CSV = os.path.join(WORK_DIR, "CDS_DESI_DR11_Corrugations_N764.csv")

# Output Subdirectories
CUTOUTS_DIR = os.path.join(WORK_DIR, "fits_cutouts_dr11")
ALIGNED_DIR = os.path.join(WORK_DIR, "aligned_clean_cubes")
PLOTS_DIR = os.path.join(WORK_DIR, "diagnostic_pdfs")
SUPERVISOR_LOG = os.path.join(WORK_DIR, "run_supervisor_log.csv")

# Resolution-Limited Survey Physics Constants
AZ_MIN_KPC = 0.200          # Minimum physical wave amplitude floor [kpc]
NZ_MIN_PX = 2.20            # Minimum vertical pixel displacement [px]
D25_MIN_PX = 150.0          # Minimum radial baseline diameter [px]
INCLINATION_MIN_DEG = 85.0  # Minimum edge-on disk inclination [deg]
Q0_INTRINSIC = 0.20         # Intrinsic late-type disk flattening
NATIVE_PIXSCALE = 0.262     # DESI Legacy Surveys native pixel scale [arcsec/px]
H0_KMS_MPC = 74.6           # Hubble constant aligned with Cosmicflows-4 [km/s/Mpc]
