import os, time, shutil, tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.features import rasterize
from shapely.geometry import LineString, MultiLineString
from shapely.ops import unary_union
import geopandas as gpd


# ===================== PATHS / CONFIG =====================
DTM_FOLDER = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\Raster Files\Extracted rasters\DTM"
OUT_DIR    = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\Raster Files\ST69nw\Slope gradient map"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_EXCEL_DIR = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Phase 2\Excel\Suitability dependant growth variables\Nucleation simulation"
os.makedirs(OUT_EXCEL_DIR, exist_ok=True)

# Existing saltmarsh source layer
INITIAL_MARSH_SHP = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Saltmarsh extent and zonation\Saltmarsh_Extents_and_ZonationPolygon.shp"

# Barrage boundaries (linework OK; will buffer)
BARRAGE_SHP      = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Barrage boundaries.shp"
BARRAGE_BUFFER_M = 250  # set to 0 if already polygons

# Sediment polygons
SEDIMENT_SHP = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Sediment composition\Seabed sediment\BGS_250k_SeaBedSediments_WGS84_v3.shp"
SED_FIELD    = "FOLK_D50"

# Tile band lookup (Excel)
ATTENUATION_XLSX = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\Excel\saltmarsh_elevation_stats_by_DTM_tile.xlsx"
DEFAULT_BAND = (-2.0, 0.0)

# Scenarios
ATTENUATION_LEVELS_M = [0.5, 1.0, 1.5, 2.0]
MODEL_NAME = "spatial_propagule_per_cell_germination_prob_lateral_ctw_footprint_includes_sb_cbl_v5"

# Simulation years
N_YEARS = 100

# Raster output resolution control
RESAMPLE_FACTOR = 10

# OUTPUT EXCEL
OUT_XLSX = os.path.join(
    OUT_EXCEL_DIR,
    "saltmarsh_spatial_propagule_per_cell_germination_prob_lateral_v5.xlsx"
)

# ===================== Slope thresholds (percent slope) =====================
THRESH_OPT_MIN = 1.0
THRESH_OPT_MAX = 4.0
THRESH_SUB_MAX = 7.0

# ===================== Suitability interpretation =====================
TARGETS = [
    ("optimal",                     [1]),
    ("optimal_suboptimal",          [1, 2]),
    ("optimal_suboptimal_suitable", [1, 2, 3]),
    ("all_modelled",                [1, 2, 3, 4]),
]

# ===================== Suitability-dependent lateral growth rates =====================
GROWTH_BY_SUITABILITY = {
    1: 6.0,   # optimal
    2: 3.5,   # good / sub-optimal
    3: 0.6,   # possible / marginal
    4: 0.0    # least suitable / no colonisation
}

# ===================== Distal seeding — destination suitability weights =====================.
DISTAL_SEED_WEIGHT = {
    1: 1.0,   # optimal
    2: 0.5,   # sub-optimal
    3: 0.1,   # marginal
    4: 0.0    # unsuitable — cannot establish
}

# ===================== Intertidal germination probabilities =====================
# Each propagule independently draws one zone with equal (1/3) probability,
# then runs a Bernoulli trial against that zone's germination rate.
# Only propagules that pass germination proceed to select a destination cell.
#
# Source: Zhao et al. (2020) — Seed dispersal capacity and post-dispersal fate
# of Spartina alterniflora in saltmarshes of the Yangtze Estuary.
#   HIT (high intertidal zone):  37% germination success
#   MIT (mid intertidal zone):   32% germination success
#   LIT (low intertidal zone):   14% germination success
#
# Effective mean germination rate = (0.37 + 0.32 + 0.14) / 3 ≈ 27.7%
GERMINATION_PROBS = [0.37, 0.32, 0.14]   # HIT, MIT, LIT

# Controls overall lateral uptake speed
SPREAD_PRESSURE_FACTOR = 1.0

# ===================== Sediment grading =====================
SEDIMENT_ORDER = [
    "MUD","SANDY MUD","SLIGHTLY GRAVELLY SANDY MUD","CLAY AND SAND","SLIGHTLY GRAVELLY MUD","GRAVELLY MUD",
    "MUDDY SAND","SLIGHTLY GRAVELLY MUDDY SAND","GRAVELLY MUDDY SAND",
    "SAND","SAND (FRENCH CLASSIFICATION)","SLIGHTLY GRAVELLY SAND","SLIGHTLY GRAVELLY SANDY MUD",
    "GRAVELLY SAND","GRAVELLY SAND [FRENCH CLASSIFICATION]","SANDY GRAVEL","SANDY GRAVEL (FRENCH CLASSIFICATION)",
    "MUDDY GRAVEL","MUDDY SANDY GRAVEL","GRAVEL, SAND AND SILT",
    "GRAVEL","GRAVEL (FRENCH CLASSIFICATION)",
    "MUSSEL DEPOSIT","DIAMICTON","ROCK AND SEDIMENT","ROCK OR DIAMICTON","UNDIFFERENTIATED SOLID ROCK"
]
SEDIMENT_GRADE = {sed_type: i for i, sed_type in enumerate(SEDIMENT_ORDER, start=1)}



# Logging

def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)



# Helpers

def read_excel_safely(xlsx_path: str) -> pd.DataFrame:
    try:
        return pd.read_excel(xlsx_path, engine="openpyxl")
    except PermissionError:
        tmp_path = os.path.join(tempfile.gettempdir(), f"_tmp_{os.path.basename(xlsx_path)}")
        shutil.copy2(xlsx_path, tmp_path)
        return pd.read_excel(tmp_path, engine="openpyxl")


def parse_tile_id(dtm_path: str) -> str:
    base = os.path.basename(dtm_path)
    return base.split("_")[0].strip()


def to_polygon(g):
    """
    Convert geometry to polygon suitable for rasterisation.
    FIX (Bug 4): raises a clear ValueError if linework is supplied with
    BARRAGE_BUFFER_M == 0 instead of silently returning None.
    """
    if g is None or g.is_empty:
        return None
    if isinstance(g, (LineString, MultiLineString)):
        if BARRAGE_BUFFER_M > 0:
            return g.buffer(BARRAGE_BUFFER_M)
        raise ValueError(
            "Barrage input geometry is linework but BARRAGE_BUFFER_M == 0. "
            "Set BARRAGE_BUFFER_M > 0 to buffer lines into polygons, "
            "or supply polygon geometries directly."
        )
    return g


def mosaic_rasters(file_list, out_path, dtype, nodata, res, crs):
    if not file_list:
        raise RuntimeError(f"No rasters supplied to mosaic for {out_path}")

    srcs = [rasterio.open(p) for p in file_list]
    try:
        arr, tfm = merge(srcs, nodata=nodata, res=res)
    finally:
        for s in srcs:
            s.close()

    with rasterio.open(file_list[0]) as src_ref:
        profile = src_ref.profile.copy()

    profile.update({
        "height":    arr.shape[1],
        "width":     arr.shape[2],
        "transform": tfm,
        "dtype":     dtype,
        "nodata":    nodata,
        "count":     1,
        "crs":       crs
    })

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr[0], 1)

    return arr[0], tfm


def rasterize_geom_to_match(geom, out_shape, transform):
    return rasterize(
        [(geom, 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True
    ).astype(bool)


def rasterize_geoms_to_match(gdf, out_shape, transform):
    shapes = [(geom, 1) for geom in gdf.geometry if geom is not None and not geom.is_empty]
    if not shapes:
        return np.zeros(out_shape, dtype=bool)
    return rasterize(
        shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True
    ).astype(bool)


def compute_slope_percent(dem_band, px_y, px_x, valid_mask):
    dz_dy, dz_dx = np.gradient(dem_band, px_y, px_x)
    slope = 100.0 * np.sqrt(dz_dx**2 + dz_dy**2).astype("float32")
    slope[~valid_mask] = np.nan
    slope[np.isinf(slope)] = np.nan
    return slope


def slope_class_from_percent(slope, band_mask):
    """
    Class 1 (optimal):    1% – 4%
    Class 2 (sub-optimal):0% – 1%  OR  4% – 7%
    Class 4 (unsuitable): > 7%
    FIX (Bug 1): slopes > THRESH_SUB_MAX correctly assigned class 4, not 3.
    """
    c = np.full(slope.shape, 255, dtype="uint8")
    ok = band_mask & (~np.isnan(slope))

    c[ok & (slope >= THRESH_OPT_MIN) & (slope <= THRESH_OPT_MAX)] = 1
    c[ok & (slope < THRESH_OPT_MIN)]                               = 2
    c[ok & (slope > THRESH_OPT_MAX) & (slope <= THRESH_SUB_MAX)]  = 2
    c[ok & (slope > THRESH_SUB_MAX)]                               = 4
    return c


def combine_slope_and_sediment_to_suitability(slope_class, sed_grade):
    suit  = np.full(slope_class.shape, 255, dtype="uint8")
    valid = slope_class != 255

    has_sed = sed_grade > 0
    no_sed  = sed_grade == 0
    fine    = sed_grade <= 2
    coarse  = sed_grade > 2

    suit[valid & has_sed & (slope_class == 1) & fine]   = 1
    suit[valid & has_sed & (slope_class == 1) & coarse] = 2
    suit[valid & has_sed & (slope_class == 2) & fine]   = 2
    suit[valid & has_sed & (slope_class == 2) & coarse] = 3
    suit[valid & has_sed & (slope_class == 3)]          = 4

    suit[valid & no_sed & (slope_class == 1)] = 2
    suit[valid & no_sed & (slope_class == 2)] = 3
    suit[valid & no_sed & (slope_class == 3)] = 4

    # Slope class 4 (>7%) always unsuitable regardless of sediment
    suit[valid & (slope_class == 4)]          = 4

    return suit


def count_colonised_neighbours(mask):
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    out    = np.zeros(mask.shape, dtype=np.uint8)
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            out += padded[1+dr:1+dr+mask.shape[0], 1+dc:1+dc+mask.shape[1]]
    return out


def weighted_sample_indices(flat_indices, weights, n_take, rng):
    if n_take <= 0 or flat_indices.size == 0:
        return np.array([], dtype=np.int64)

    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        return np.array([], dtype=np.int64)

    n_take = min(n_take, flat_indices.size)
    p = w / w.sum()
    chosen_pos = rng.choice(np.arange(flat_indices.size), size=n_take, replace=False, p=p)
    return flat_indices[chosen_pos]


def distal_seed_step(colonised, suit_raster, allowed_mask, distal_seed_weight,
                     germination_probs, rng):
    """
    Propagule dispersal with intertidal germination probability.

    Every colonised cell dispatches one propagule. Each propagule independently:
      1. Draws one of three intertidal zones with equal (1/3) probability.
      2. Runs a Bernoulli trial against that zone's germination rate
         (HIT=37%, MIT=32%, LIT=14%).
      3. If germination succeeds, draws a destination from ALL allowed cells
         (colonised + uncolonised), weighted by destination suitability.
      4. If the destination is already colonised the propagule is discarded.
         Only propagules landing on uncolonised cells register a new event.

    FIX (v5b): destination pool is now ALL allowed cells, not just uncolonised
    ones. Previously every germinated propagule was guaranteed to land on an
    uncolonised cell, artificially inflating colonisation rate as the marsh grew.
    Now propagules landing on existing marsh are silently discarded, correctly
    reflecting undirected dispersal. As marsh matures, a growing fraction of
    propagules are wasted — naturally slowing distal colonisation over time.

    All zone draws and Bernoulli trials are fully vectorised.
    Destination draws are made with replacement then de-duplicated — if multiple
    propagules land on the same uncolonised cell it colonises exactly once.

    Returns a boolean mask of newly seeded cells (same shape as suit_raster).
    """
    n_colonised = int(colonised.sum())
    if n_colonised == 0:
        return np.zeros(suit_raster.shape, dtype=bool)

    # --- Step 1: draw a germination probability for each propagule ---
    zone_probs  = np.array(germination_probs, dtype=np.float64)
    drawn_probs = rng.choice(zone_probs, size=n_colonised)

    # --- Step 2: Bernoulli trial ---
    germinated = rng.random(n_colonised) < drawn_probs
    n_seeds    = int(germinated.sum())

    if n_seeds == 0:
        return np.zeros(suit_raster.shape, dtype=bool)

    # --- Step 3: draw destinations from ALL allowed cells ---
    # Pool includes colonised + uncolonised; colonised hits are discarded in step 4.
    flat_allowed = np.flatnonzero(allowed_mask)

    if flat_allowed.size == 0:
        return np.zeros(suit_raster.shape, dtype=bool)

    dest_weights = np.array(
        [distal_seed_weight.get(int(suit_raster.flat[i]), 0.0) for i in flat_allowed],
        dtype=np.float64
    )

    w = np.where(np.isfinite(dest_weights) & (dest_weights > 0), dest_weights, 0.0)
    if w.sum() <= 0:
        return np.zeros(suit_raster.shape, dtype=bool)

    p = w / w.sum()

    # Draw n_seeds destinations with replacement from the full allowed pool
    n_draw = min(n_seeds, flat_allowed.size)
    chosen = rng.choice(flat_allowed, size=n_draw, replace=True, p=p)

    # --- Step 4: discard propagules landing on already-colonised cells ---
    # Only unique uncolonised destinations register a new colonisation event.
    unique   = np.unique(chosen)
    new_hits = unique[~colonised.flat[unique]]

    seeded = np.zeros(suit_raster.shape, dtype=bool)
    seeded.flat[new_hits] = True
    return seeded


def spatial_growth_simulation(
    suit_raster,
    allowed_mask,
    initial_source_mask,
    px_size_m,
    px_area_ha,
    years,
    growth_by_suitability,
    distal_seed_weight=None,
    germination_probs=None,
    spread_pressure_factor=1.0,
    progress_label="",
    seed=None,
):
    """
    Spatially explicit saltmarsh colonisation model — v5.

    Year 1:
      - No colonised source cells exist yet; exactly one seed placed using
        destination suitability weights.

    Year 2+:
      - LATERAL EXPANSION runs first (v5a fix):
          Frontier cells colonised at class-specific metre rates. Metre
          accumulator spent on the established frontier only. Capped at
          2x annual rate (Bug 3 fix). Distal seeds placed after this step
          cannot inherit accumulated metres — they start fresh next year.

      - DISTAL SEEDING runs after lateral expansion (v5b fix):
          Every colonised cell dispatches one propagule. Each propagule draws
          an intertidal germination probability and runs a Bernoulli trial.
          Germinated propagules draw a destination from ALL allowed cells
          (colonised + uncolonised). Those landing on existing marsh are
          discarded. As marsh matures, more propagules are wasted, naturally
          slowing distal colonisation without any artificial tuning.

    Returns:
      new_ha[years], cum_ha[years]
    """
    rng = np.random.default_rng(seed)   # Bug 2 fix: caller-supplied seed

    if distal_seed_weight is None:
        distal_seed_weight = {1: 1.0, 2: 0.5, 3: 0.1, 4: 0.0}
    if germination_probs is None:
        germination_probs = [0.37, 0.32, 0.14]

    colonised = initial_source_mask.copy() & allowed_mask
    if not colonised.any():
        colonised = np.zeros(suit_raster.shape, dtype=bool)

    new_ha = np.zeros(years, dtype=np.float64)
    cum_ha = np.zeros(years, dtype=np.float64)

    cumulative  = colonised.sum() * px_area_ha
    meter_accum = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

    log(f"{progress_label} simulation started | initial colonised ha = {cumulative:.2f}")

    for y in range(years):
        yearly_new = np.zeros(suit_raster.shape, dtype=bool)
        remaining  = allowed_mask & (~colonised)

        if not remaining.any():
            new_ha[y] = 0.0
            cum_ha[y] = cumulative
            if (y + 1) == 1 or (y + 1) % 10 == 0 or (y + 1) == years:
                log(f"{progress_label} year {y+1}/{years} | no remaining candidate cells")
            continue

        # ------------------------------------------------------------
        # YEAR 1 — one distal seed, destination-suitability weighted.
        # No colonised source cells exist yet so propagule count = 1.
        # ------------------------------------------------------------
        if y == 0:
            flat_idx = np.flatnonzero(remaining)
            if flat_idx.size > 0:
                weights = np.array(
                    [distal_seed_weight.get(int(suit_raster.flat[i]), 0.0) for i in flat_idx],
                    dtype=np.float64
                )
                chosen = weighted_sample_indices(flat_idx, weights, 1, rng)
                yearly_new.flat[chosen] = True

            colonised  |= yearly_new
            gained_ha   = np.sum(yearly_new) * px_area_ha
            cumulative += gained_ha
            new_ha[y]   = gained_ha
            cum_ha[y]   = cumulative

            log(
                f"{progress_label} year {y+1}/{years} | initial seed | "
                f"new_ha={new_ha[y]:.4f} | cumulative={cum_ha[y]:.4f}"
            )
            continue

        # ------------------------------------------------------------
        # YEAR 2+
        # Order: lateral expansion first, then distal seeding.
        #
        # FIX (v5a): running lateral expansion before applying distal seeds
        # ensures the metre accumulator is spent only on the established
        # frontier. A freshly placed distal pixel cannot inherit accumulated
        # metres from the main marsh — it starts with a clean accumulator
        # next year.
        # ------------------------------------------------------------

        # --- LATERAL EXPANSION ---
        neigh_count = count_colonised_neighbours(colonised)
        frontier    = (allowed_mask & (~colonised)) & (neigh_count > 0)

        for sclass in [1, 2, 3, 4]:
            rate_m_per_yr = float(growth_by_suitability.get(sclass, 0.0))
            if rate_m_per_yr <= 0:
                continue

            class_frontier = frontier & (suit_raster == sclass)
            meter_accum[sclass] += rate_m_per_yr

            if not class_frontier.any():
                continue

            class_budget_cells = int(np.floor(
                (meter_accum[sclass] / px_size_m) * spread_pressure_factor
            ))
            if class_budget_cells <= 0:
                continue

            flat_idx = np.flatnonzero(class_frontier)
            weights  = np.ones(flat_idx.size, dtype=np.float64)
            chosen   = weighted_sample_indices(flat_idx, weights, class_budget_cells, rng)
            yearly_new.flat[chosen] = True

            used_cells = chosen.size
            meter_accum[sclass] = max(
                0.0,
                meter_accum[sclass] - (used_cells * px_size_m / max(spread_pressure_factor, 1e-9))
            )

        # Bug 3 fix: cap accumulator to prevent burst colonisation from
        # a blocked frontier banking up metres unboundedly
        for sclass in [1, 2, 3, 4]:
            max_carry = growth_by_suitability.get(sclass, 0.0) * 2.0
            meter_accum[sclass] = min(meter_accum[sclass], max_carry)

        # Apply lateral expansion before distal seeding
        colonised |= yearly_new

        # --- DISTAL SEEDING ---
        # FIX (v5b): sample from all allowed cells; discard hits on colonised.
        # Propagules landing on existing marsh achieve nothing, naturally
        # slowing distal colonisation as the marsh matures.
        seeded     = distal_seed_step(
            colonised, suit_raster, allowed_mask,
            distal_seed_weight, germination_probs, rng
        )
        yearly_new |= seeded
        colonised  |= seeded

        gained_ha   = np.sum(yearly_new) * px_area_ha
        cumulative += gained_ha
        new_ha[y]   = gained_ha
        cum_ha[y]   = cumulative

        if (y + 1) == 1 or (y + 1) % 10 == 0 or (y + 1) == years:
            log(
                f"{progress_label} year {y+1}/{years} | "
                f"colonised_cells={int(colonised.sum())} | "
                f"new_ha={new_ha[y]:.2f} | cumulative={cum_ha[y]:.2f}"
            )

    log(f"{progress_label} simulation finished | final cumulative ha = {cumulative:.2f}")
    return new_ha, cum_ha


# ================================================================================================
# Load lookup + DTMs + vectors
# ================================================================================================
log("Starting model run")
log(f"DTM folder: {DTM_FOLDER}")
log(f"Output Excel: {OUT_XLSX}")

if not os.path.exists(ATTENUATION_XLSX):
    raise FileNotFoundError(f"Excel file not found:\n{ATTENUATION_XLSX}")

if not os.path.exists(INITIAL_MARSH_SHP):
    raise FileNotFoundError(
        f"Existing saltmarsh shapefile not found:\n{INITIAL_MARSH_SHP}\n"
        f"You need to supply this for the model."
    )

att_df = read_excel_safely(ATTENUATION_XLSX)
if att_df.shape[1] < 4:
    raise ValueError(f"Excel must have at least 4 columns (A–D). Found {att_df.shape[1]} columns.")

tile_series  = att_df.iloc[:, 1].astype(str).str.strip()
upper_series = pd.to_numeric(att_df.iloc[:, 3], errors="coerce")

ATTENUATION_LOOKUP = (
    pd.DataFrame({"tile_id": tile_series, "band_max": upper_series})
      .dropna(subset=["tile_id", "band_max"])
      .drop_duplicates(subset=["tile_id"], keep="last")
      .set_index("tile_id")["band_max"]
      .to_dict()
)

dtm_files = []
for root, _, files in os.walk(DTM_FOLDER):
    for fn in files:
        if fn.lower().endswith(".tif"):
            dtm_files.append(os.path.join(root, fn))
dtm_files = sorted(set(dtm_files))
if not dtm_files:
    raise FileNotFoundError(f"No .tif files found under:\n{DTM_FOLDER}")

with rasterio.open(dtm_files[0]) as src0:
    base_crs = src0.crs
    if base_crs is None:
        raise ValueError("First DTM has no CRS. Define CRS and re-save.")
    orig_res = src0.transform.a
out_res = orig_res * RESAMPLE_FACTOR

log(f"Base CRS: {base_crs}")
log(f"Native resolution: {orig_res} m -> output mosaic resolution: {out_res} m")

if not os.path.exists(BARRAGE_SHP):
    raise FileNotFoundError(f"Barrage shapefile not found:\n{BARRAGE_SHP}")

barrage = gpd.read_file(BARRAGE_SHP)
if barrage.empty:
    raise RuntimeError("Barrage shapefile contains no features.")
if barrage.crs is None:
    raise ValueError("Barrage shapefile has no CRS defined.")
if barrage.crs != base_crs:
    barrage = barrage.to_crs(base_crs)

barrage = barrage.explode(index_parts=False).reset_index(drop=True)
barrage["_cx"] = barrage.geometry.centroid.x
barrage = barrage.sort_values("_cx").reset_index(drop=True)
barrage["Barrage_ID"] = np.arange(1, len(barrage) + 1)

BARRAGE_NAME_BY_ID = {
    2: "Cardiff Bay Lagoon",
    3: "Cardiff to Weston",
    4: "Shoots Barrage"
}

barrage["barrage_index"] = barrage["Barrage_ID"]
barrage["Barrage_name"]  = barrage["barrage_index"].map(BARRAGE_NAME_BY_ID).fillna(
    barrage["Barrage_ID"].apply(lambda i: f"barrage_{int(i):02d}")
)

barrage_area             = barrage.copy()
barrage_area["geometry"] = barrage_area.geometry.apply(to_polygon)
barrage_area             = barrage_area.dropna(subset=["geometry"]).copy()
barrage_area             = barrage_area[~barrage_area.geometry.is_empty].copy()

if barrage_area.empty:
    raise RuntimeError("No usable barrage polygons. If linework, set BARRAGE_BUFFER_M > 0.")

barrage_area = barrage_area[barrage_area["barrage_index"].isin([2, 3, 4])].copy()

geom_by_idx = {
    int(row["barrage_index"]): row.geometry
    for _, row in barrage_area.iterrows()
}

for req in [2, 3, 4]:
    if req not in geom_by_idx:
        raise RuntimeError(f"Required barrage index {req} missing from barrage geometry table.")

analysis_geom_by_idx = {
    2: geom_by_idx[2],
    4: geom_by_idx[4],
    3: unary_union([geom_by_idx[3], geom_by_idx[4], geom_by_idx[2]])
}

analysis_name_by_idx = {
    2: "Cardiff Bay Lagoon",
    3: "Cardiff to Weston",
    4: "Shoots Barrage"
}

if not os.path.exists(SEDIMENT_SHP):
    raise FileNotFoundError(f"Sediment shapefile not found:\n{SEDIMENT_SHP}")

sed_gdf = gpd.read_file(SEDIMENT_SHP)
if sed_gdf.crs != base_crs:
    sed_gdf = sed_gdf.to_crs(base_crs)

sed_gdf[SED_FIELD]   = sed_gdf[SED_FIELD].astype(str).str.strip()
sed_gdf["sed_grade"] = sed_gdf[SED_FIELD].map(SEDIMENT_GRADE).fillna(0).astype("uint8")

sed_shapes_to_burn = [
    (geom, grade)
    for geom, grade in zip(sed_gdf.geometry, sed_gdf["sed_grade"])
    if geom is not None and not geom.is_empty
]

marsh_gdf = gpd.read_file(INITIAL_MARSH_SHP)
if marsh_gdf.empty:
    raise RuntimeError("Initial saltmarsh shapefile contains no features.")
if marsh_gdf.crs is None:
    raise ValueError("Initial saltmarsh shapefile has no CRS defined.")
if marsh_gdf.crs != base_crs:
    marsh_gdf = marsh_gdf.to_crs(base_crs)

log(f"Initial marsh features: {len(marsh_gdf)}")


# ================================================================================================
# Main loop
# ================================================================================================
t0 = time.time()

growth_rows = []
prop_rows   = []

for thickness_m in ATTENUATION_LEVELS_M:
    log("=" * 80)
    log(f"Starting attenuation scenario {thickness_m:.1f} m | model={MODEL_NAME}")
    log(
        f"Growth rates: "
        f"s1={GROWTH_BY_SUITABILITY[1]}, "
        f"s2={GROWTH_BY_SUITABILITY[2]}, "
        f"s3={GROWTH_BY_SUITABILITY[3]}, "
        f"s4={GROWTH_BY_SUITABILITY[4]}"
    )

    suf = f"_{str(thickness_m).replace('.','p')}m"

    tile_slope_files = []
    tile_class_files = []

    log(f"Processing {len(dtm_files)} DTM tiles for attenuation {thickness_m:.1f} m")

    for tile_num, dtm_path in enumerate(dtm_files, start=1):
        tile_t0 = time.time()
        log(f"Tile {tile_num}/{len(dtm_files)} | {os.path.basename(dtm_path)}")

        tile_id = parse_tile_id(dtm_path)

        if tile_id in ATTENUATION_LOOKUP:
            band_max = float(ATTENUATION_LOOKUP[tile_id])
            band_min = band_max - float(thickness_m)
        else:
            band_min, band_max = DEFAULT_BAND

        with rasterio.open(dtm_path) as src:
            dem    = src.read(1).astype("float32")
            nodata = src.nodata
            if nodata is not None:
                dem[dem == nodata] = np.nan

            transform = src.transform
            px_x      = transform.a
            px_y      = -transform.e

            band_mask = (~np.isnan(dem)) & (dem >= band_min) & (dem <= band_max)
            dem_band  = np.where(band_mask, dem, np.nan)

            slope       = compute_slope_percent(dem_band, px_y, px_x, band_mask)
            slope_class = slope_class_from_percent(slope, band_mask)

            slope_tile_path = os.path.join(OUT_DIR, f"_tmp_slope_{tile_id}{suf}.tif")
            class_tile_path = os.path.join(OUT_DIR, f"_tmp_class_{tile_id}{suf}.tif")

            slope_profile = src.profile.copy()
            slope_profile.update({"dtype": "float32", "nodata": np.float32(np.nan), "count": 1})
            with rasterio.open(slope_tile_path, "w", **slope_profile) as dst:
                dst.write(slope, 1)

            class_profile = src.profile.copy()
            class_profile.update({"dtype": "uint8", "nodata": 255, "count": 1})
            with rasterio.open(class_tile_path, "w", **class_profile) as dst:
                dst.write(slope_class, 1)

            tile_slope_files.append(slope_tile_path)
            tile_class_files.append(class_tile_path)

        log(f"Finished tile {tile_num}/{len(dtm_files)} in {round(time.time() - tile_t0, 2)} s")

    slope_mosaic_path = os.path.join(OUT_DIR, f"slope_percent_band_mosaic{suf}.tif")
    class_mosaic_path = os.path.join(OUT_DIR, f"slope_class_band_mosaic{suf}.tif")

    log(f"Starting mosaics for attenuation {thickness_m:.1f} m")
    slope_mosaic, out_transform = mosaic_rasters(
        tile_slope_files, slope_mosaic_path, "float32", np.float32(np.nan), out_res, base_crs
    )
    class_mosaic, _ = mosaic_rasters(
        tile_class_files, class_mosaic_path, "uint8", 255, out_res, base_crs
    )
    log(f"Finished mosaics for attenuation {thickness_m:.1f} m")

    log(f"Rasterising sediment for attenuation {thickness_m:.1f} m")
    sed_grade = rasterize(
        shapes=sed_shapes_to_burn,
        out_shape=class_mosaic.shape,
        transform=out_transform,
        fill=0,
        dtype="uint8"
    )

    suit      = combine_slope_and_sediment_to_suitability(class_mosaic, sed_grade)
    suit_path = os.path.join(OUT_DIR, f"slope_sediment_suitability_mosaic{suf}.tif")

    with rasterio.open(slope_mosaic_path) as ref:
        prof = ref.profile.copy()
    prof.update({"dtype": "uint8", "nodata": 255, "count": 1})
    with rasterio.open(suit_path, "w", **prof) as dst:
        dst.write(suit, 1)

    log(f"Built suitability raster for attenuation {thickness_m:.1f} m | shape={suit.shape}")

    initial_marsh_mask_full = rasterize_geoms_to_match(marsh_gdf, suit.shape, out_transform)
    log(f"Rasterised initial marsh for attenuation {thickness_m:.1f} m")

    px_area_m2 = abs(out_transform.a * out_transform.e)
    px_area_ha = px_area_m2 / 10000.0
    px_size_m  = float(abs(out_transform.a))

    for barrage_index in [2, 3, 4]:
        barrage_name = analysis_name_by_idx[barrage_index]
        geom         = analysis_geom_by_idx[barrage_index]

        log(f"Starting barrage {barrage_name} (index {barrage_index}) for attenuation {thickness_m:.1f} m")

        br_mask   = rasterize_geom_to_match(geom, suit.shape, out_transform)
        inside    = suit[br_mask]
        modelled  = inside[np.isin(inside, [1, 2, 3, 4])]
        total_pix = int(modelled.size)

        if total_pix == 0:
            log(f"{barrage_name} has zero modelled pixels for attenuation {thickness_m:.1f} m")

            prop_rows.append({
                "attenuation": thickness_m,
                "model": MODEL_NAME,
                "barrage_index": barrage_index,
                "barrage_name": barrage_name,
                "total_modelled_ha": 0.0,
                "p_s1_optimal": 0.0,
                "p_s2_good": 0.0,
                "p_s3_possible": 0.0,
                "p_s4_least": 0.0,
                "growth_s1_m_per_yr": GROWTH_BY_SUITABILITY[1],
                "growth_s2_m_per_yr": GROWTH_BY_SUITABILITY[2],
                "growth_s3_m_per_yr": GROWTH_BY_SUITABILITY[3],
                "growth_s4_m_per_yr": GROWTH_BY_SUITABILITY[4],
            })

            for target_name, allowed_classes in TARGETS:
                for year in range(1, N_YEARS + 1):
                    growth_rows.append({
                        "attenuation": thickness_m,
                        "model": MODEL_NAME,
                        "target": target_name,
                        "barrage_index": barrage_index,
                        "Barrage_name": barrage_name,
                        "year": year,
                        "new_hectares": 0.0,
                        "cumulative": 0.0,
                        "growth_s1_m_per_yr": GROWTH_BY_SUITABILITY[1],
                        "growth_s2_m_per_yr": GROWTH_BY_SUITABILITY[2],
                        "growth_s3_m_per_yr": GROWTH_BY_SUITABILITY[3],
                        "growth_s4_m_per_yr": GROWTH_BY_SUITABILITY[4],
                    })
            continue

        pix1     = int(np.sum(modelled == 1))
        pix2     = int(np.sum(modelled == 2))
        pix3     = int(np.sum(modelled == 3))
        pix4     = int(np.sum(modelled == 4))
        total_ha = total_pix * px_area_ha

        log(f"{barrage_name} | modelled area = {total_ha:.2f} ha")

        prop_rows.append({
            "attenuation": thickness_m,
            "model": MODEL_NAME,
            "barrage_index": barrage_index,
            "barrage_name": barrage_name,
            "total_modelled_ha": total_ha,
            "p_s1_optimal":  pix1 / total_pix,
            "p_s2_good":     pix2 / total_pix,
            "p_s3_possible": pix3 / total_pix,
            "p_s4_least":    pix4 / total_pix,
            "growth_s1_m_per_yr": GROWTH_BY_SUITABILITY[1],
            "growth_s2_m_per_yr": GROWTH_BY_SUITABILITY[2],
            "growth_s3_m_per_yr": GROWTH_BY_SUITABILITY[3],
            "growth_s4_m_per_yr": GROWTH_BY_SUITABILITY[4],
        })

        initial_source = initial_marsh_mask_full & br_mask

        for target_name, allowed_classes in TARGETS:
            log(f"{barrage_name} | attenuation {thickness_m:.1f} m | target {target_name} | classes {allowed_classes}")

            allowed = br_mask & np.isin(suit, allowed_classes)

            # Bug 2 fix: unique reproducible seed per simulation
            seed = hash((thickness_m, barrage_index, target_name)) % (2 ** 32)

            sim_t0 = time.time()
            new_ha, cum_ha = spatial_growth_simulation(
                suit_raster            = suit,
                allowed_mask           = allowed,
                initial_source_mask    = initial_source,
                px_size_m              = px_size_m,
                px_area_ha             = px_area_ha,
                years                  = N_YEARS,
                growth_by_suitability  = GROWTH_BY_SUITABILITY,
                distal_seed_weight     = DISTAL_SEED_WEIGHT,
                germination_probs      = GERMINATION_PROBS,
                spread_pressure_factor = SPREAD_PRESSURE_FACTOR,
                progress_label         = f"[{barrage_name} | att={thickness_m:.1f} | target={target_name}]",
                seed                   = seed,
            )
            log(f"{barrage_name} | {target_name} finished in {round(time.time() - sim_t0, 2)} s")

            for i in range(N_YEARS):
                growth_rows.append({
                    "attenuation": thickness_m,
                    "model": MODEL_NAME,
                    "target": target_name,
                    "barrage_index": barrage_index,
                    "Barrage_name": barrage_name,
                    "year": int(i + 1),
                    "new_hectares": float(new_ha[i]),
                    "cumulative":   float(cum_ha[i]),
                    "growth_s1_m_per_yr": GROWTH_BY_SUITABILITY[1],
                    "growth_s2_m_per_yr": GROWTH_BY_SUITABILITY[2],
                    "growth_s3_m_per_yr": GROWTH_BY_SUITABILITY[3],
                    "growth_s4_m_per_yr": GROWTH_BY_SUITABILITY[4],
                })

    for p in tile_slope_files + tile_class_files:
        try:
            os.remove(p)
        except Exception:
            pass


# ================================================================================================
# Build dataframes + export Excel
# ================================================================================================
log("Building final dataframes")

df_growth = pd.DataFrame(growth_rows)
df_growth = df_growth[
    [
        "attenuation", "model", "target",
        "barrage_index", "Barrage_name", "year",
        "new_hectares", "cumulative",
        "growth_s1_m_per_yr", "growth_s2_m_per_yr",
        "growth_s3_m_per_yr", "growth_s4_m_per_yr"
    ]
].sort_values(
    ["target", "attenuation", "barrage_index", "year"],
    ascending=[True, True, True, True]
)

df_prop = pd.DataFrame(prop_rows)[
    [
        "attenuation", "model", "barrage_index", "barrage_name",
        "total_modelled_ha",
        "p_s1_optimal", "p_s2_good", "p_s3_possible", "p_s4_least",
        "growth_s1_m_per_yr", "growth_s2_m_per_yr",
        "growth_s3_m_per_yr", "growth_s4_m_per_yr"
    ]
].sort_values(["attenuation", "barrage_index"])

log("Writing Excel output")

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
    df_growth.to_excel(xw, sheet_name="Sheet2_R_tidy",           index=False)
    df_prop.to_excel(  xw, sheet_name="Suitability_Proportions", index=False)

log(f"Saved Excel: {OUT_XLSX}")
log(f"Rows Sheet2_R_tidy:           {len(df_growth)}")
log(f"Rows Suitability_Proportions: {len(df_prop)}")
log(f"Done in {round(time.time() - t0, 2)} s")