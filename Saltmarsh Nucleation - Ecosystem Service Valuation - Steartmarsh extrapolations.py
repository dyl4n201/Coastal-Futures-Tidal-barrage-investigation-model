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

INITIAL_MARSH_SHP = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Saltmarsh extent and zonation\Saltmarsh_Extents_and_ZonationPolygon.shp"
BARRAGE_SHP       = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Barrage boundaries.shp"
BARRAGE_BUFFER_M  = 250
SEDIMENT_SHP      = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Sediment composition\Seabed sediment\BGS_250k_SeaBedSediments_WGS84_v3.shp"
SED_FIELD         = "FOLK_D50"
ATTENUATION_XLSX  = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\Excel\saltmarsh_elevation_stats_by_DTM_tile.xlsx"
DEFAULT_BAND      = (-2.0, 0.0)

ATTENUATION_LEVELS_M = [0.5, 1.0, 1.5, 2.0]
MODEL_NAME = "spatial_propagule_per_cell_germination_prob_lateral_ctw_footprint_includes_sb_cbl_v10"
N_YEARS    = 100
N_RUNS     = 10
RESAMPLE_FACTOR = 10

OUT_XLSX = os.path.join(
    OUT_EXCEL_DIR,
    "saltmarsh_nucleation_ecosystem_services_v1.xlsx"
)

# ===================== Ecosystem services valuation parameters =====================
# Based on: 300 ha delivering £490,000–£910,000/yr → £1,500–£3,000/ha/yr (mature)
# Pioneer rate is 1/3 of mature range: £500–£1,000/ha/yr
PIONEER_AGE  = 20      # years — cohorts older than this switch to mature rate
PIONEER_MIN  = 500     # £/ha/yr  Pioneer lower bound
PIONEER_MAX  = 1000    # £/ha/yr  Pioneer upper bound (inclusive)
MATURE_MIN   = 1500    # £/ha/yr  Mature lower bound
MATURE_MAX   = 3000    # £/ha/yr  Mature upper bound (inclusive)
ECO_SEED     = 99      # fixed seed for ecosystem services RNG

# ===================== Slope thresholds =====================
THRESH_OPT_MIN = 1.0
THRESH_OPT_MAX = 4.0
THRESH_SUB_MAX = 7.0

TARGETS = [
    ("optimal",                     [1]),
    ("optimal_suboptimal",          [1, 2]),
    ("optimal_suboptimal_suitable", [1, 2, 3]),
]

GROWTH_BY_SUITABILITY = {1: 6.0, 2: 3.5, 3: 0.6, 4: 0.0}

DISTAL_SEED_WEIGHT = {1: 1.0, 2: 0.5, 3: 0.1, 4: 0.0}

GERMINATION_PROBS = [0.37, 0.32, 0.14]

SPREAD_PRESSURE_FACTOR = 1.0

# ===================== Sediment grading =====================
SEDIMENT_ORDER = [
    "MUD","SANDY MUD","SLIGHTLY GRAVELLY SANDY MUD","CLAY AND SAND",
    "SLIGHTLY GRAVELLY MUD","GRAVELLY MUD","MUDDY SAND",
    "SLIGHTLY GRAVELLY MUDDY SAND","GRAVELLY MUDDY SAND","SAND",
    "SAND (FRENCH CLASSIFICATION)","SLIGHTLY GRAVELLY SAND",
    "SLIGHTLY GRAVELLY SANDY MUD","GRAVELLY SAND",
    "GRAVELLY SAND [FRENCH CLASSIFICATION]","SANDY GRAVEL",
    "SANDY GRAVEL (FRENCH CLASSIFICATION)","MUDDY GRAVEL",
    "MUDDY SANDY GRAVEL","GRAVEL, SAND AND SILT","GRAVEL",
    "GRAVEL (FRENCH CLASSIFICATION)","MUSSEL DEPOSIT","DIAMICTON",
    "ROCK AND SEDIMENT","ROCK OR DIAMICTON","UNDIFFERENTIATED SOLID ROCK"
]
SEDIMENT_GRADE = {s: i for i, s in enumerate(SEDIMENT_ORDER, start=1)}



# Logging

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)



# Spatial model helpers (unchanged from v10/v12)

def read_excel_safely(xlsx_path):
    try:
        return pd.read_excel(xlsx_path, engine="openpyxl")
    except PermissionError:
        tmp = os.path.join(tempfile.gettempdir(), f"_tmp_{os.path.basename(xlsx_path)}")
        shutil.copy2(xlsx_path, tmp)
        return pd.read_excel(tmp, engine="openpyxl")

def parse_tile_id(dtm_path):
    return os.path.basename(dtm_path).split("_")[0].strip()

def to_polygon(g):
    if g is None or g.is_empty:
        return None
    if isinstance(g, (LineString, MultiLineString)):
        if BARRAGE_BUFFER_M > 0:
            return g.buffer(BARRAGE_BUFFER_M)
        raise ValueError("Barrage input is linework but BARRAGE_BUFFER_M == 0.")
    return g

def mosaic_rasters(file_list, out_path, dtype, nodata, res, crs):
    srcs = [rasterio.open(p) for p in file_list]
    try:
        arr, tfm = merge(srcs, nodata=nodata, res=res)
    finally:
        for s in srcs: s.close()
    with rasterio.open(file_list[0]) as ref:
        profile = ref.profile.copy()
    profile.update({"height": arr.shape[1], "width": arr.shape[2],
                    "transform": tfm, "dtype": dtype,
                    "nodata": nodata, "count": 1, "crs": crs})
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr[0], 1)
    return arr[0], tfm

def rasterize_geom_to_match(geom, out_shape, transform):
    return rasterize([(geom, 1)], out_shape=out_shape, transform=transform,
                     fill=0, dtype="uint8", all_touched=True).astype(bool)

def rasterize_geoms_to_match(gdf, out_shape, transform):
    shapes = [(g, 1) for g in gdf.geometry if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros(out_shape, dtype=bool)
    return rasterize(shapes, out_shape=out_shape, transform=transform,
                     fill=0, dtype="uint8", all_touched=True).astype(bool)

def compute_slope_percent(dem_band, px_y, px_x, valid_mask):
    dz_dy, dz_dx = np.gradient(dem_band, px_y, px_x)
    slope = 100.0 * np.sqrt(dz_dx**2 + dz_dy**2).astype("float32")
    slope[~valid_mask] = np.nan
    slope[np.isinf(slope)] = np.nan
    return slope

def slope_class_from_percent(slope, band_mask):
    c  = np.full(slope.shape, 255, dtype="uint8")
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
    suit[valid & no_sed  & (slope_class == 1)]          = 2
    suit[valid & no_sed  & (slope_class == 2)]          = 3
    suit[valid & no_sed  & (slope_class == 3)]          = 4
    suit[valid & (slope_class == 4)]                    = 4
    return suit

def count_colonised_neighbours(mask):
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    out    = np.zeros(mask.shape, dtype=np.uint8)
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0: continue
            out += padded[1+dr:1+dr+mask.shape[0], 1+dc:1+dc+mask.shape[1]]
    return out

def weighted_sample_indices(flat_indices, weights, n_take, rng):
    if n_take <= 0 or flat_indices.size == 0:
        return np.array([], dtype=np.int64)
    w = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if w.sum() <= 0:
        return np.array([], dtype=np.int64)
    n_take = min(n_take, flat_indices.size)
    p = w / w.sum()
    chosen = rng.choice(np.arange(flat_indices.size), size=n_take, replace=False, p=p)
    return flat_indices[chosen]

def distal_seed_step(colonised, suit_raster, allowed_mask,
                     distal_seed_weight, germination_probs, rng):
    n_col = int(colonised.sum())
    if n_col == 0:
        return np.zeros(suit_raster.shape, dtype=bool)
    drawn_probs = rng.choice(np.array(germination_probs), size=n_col)
    germinated  = rng.random(n_col) < drawn_probs
    n_seeds     = int(germinated.sum())
    if n_seeds == 0:
        return np.zeros(suit_raster.shape, dtype=bool)
    flat_allowed = np.flatnonzero(allowed_mask)
    if flat_allowed.size == 0:
        return np.zeros(suit_raster.shape, dtype=bool)
    dest_w = np.array([distal_seed_weight.get(int(suit_raster.flat[i]), 0.0)
                       for i in flat_allowed], dtype=np.float64)
    w = np.where(np.isfinite(dest_w) & (dest_w > 0), dest_w, 0.0)
    if w.sum() <= 0:
        return np.zeros(suit_raster.shape, dtype=bool)
    p      = w / w.sum()
    chosen = rng.choice(flat_allowed, size=min(n_seeds, flat_allowed.size),
                        replace=True, p=p)
    unique   = np.unique(chosen)
    new_hits = unique[~colonised.flat[unique]]
    seeded   = np.zeros(suit_raster.shape, dtype=bool)
    seeded.flat[new_hits] = True
    return seeded


def spatial_growth_simulation(suit_raster, allowed_mask, initial_source_mask,
                               dem_band, band_min, band_max,
                               px_size_m, px_area_ha, years,
                               growth_by_suitability, eco_rng,
                               distal_seed_weight=None,
                               germination_probs=None, spread_pressure_factor=1.0,
                               progress_label="", seed=None):
    """
    Spatially explicit saltmarsh colonisation model with pixel-level ecosystem
    services valuation.

    Valuation logic (replacing carbon sequestration from v12):
      - A cohort_year raster tracks the year each pixel was colonised (1-indexed).
      - Every year, for every colonised pixel:
          age = current_year - cohort_year + 1
          Pioneer (age <= PIONEER_AGE): rate = randint(PIONEER_MIN, PIONEER_MAX) £/ha/yr
          Mature  (age >  PIONEER_AGE): rate = randint(MATURE_MIN,  MATURE_MAX)  £/ha/yr
          pixel_value = px_area_ha * rate  (£/yr)
      - Annual eco value  = sum of all pixel contributions (£/yr)
      - Cumulative value  = cumulative sum of annual values (£)

    Valuation basis:
      Study near Severn Estuary: 300 ha → £490,000–£910,000/yr (habitat + flood protection)
      → Mature: £1,500–£3,000 /ha/yr
      → Pioneer (1/3 of mature): £500–£1,000 /ha/yr

    Returns: new_ha, cum_ha, eco_val_rate, eco_val_cum  — all length (years,)
    """
    rng = np.random.default_rng(seed)
    if distal_seed_weight is None: distal_seed_weight = {1:1.,2:.5,3:.1,4:0.}
    if germination_probs  is None: germination_probs  = [.37,.32,.14]

    colonised = initial_source_mask.copy() & allowed_mask
    if not colonised.any():
        colonised = np.zeros(suit_raster.shape, dtype=bool)

    # cohort_year[r,c] = year (1-indexed) pixel was colonised; 0 = pre-existing marsh
    cohort_year = np.zeros(suit_raster.shape, dtype=np.int16)
    # Pre-existing marsh is assigned cohort_year=0; treated as always mature (age forced > PIONEER_AGE)

    new_ha       = np.zeros(years, dtype=np.float64)
    cum_ha       = np.zeros(years, dtype=np.float64)
    eco_val_rate = np.zeros(years, dtype=np.float64)
    eco_val_cum  = np.zeros(years, dtype=np.float64)

    cumulative    = colonised.sum() * px_area_ha
    cum_eco       = 0.0
    meter_accum   = {1: 0., 2: 0., 3: 0., 4: 0.}

    band_range = float(band_max) - float(band_min)
    elev_w = ((dem_band.astype(np.float64) - float(band_min)) / band_range
              if band_range > 1e-6 else np.ones(dem_band.shape, dtype=np.float64))
    elev_w = np.where(np.isfinite(elev_w), np.clip(elev_w, 0., 1.), 0.)

    for y in range(years):
        cur_year   = y + 1   # 1-indexed year
        yearly_new = np.zeros(suit_raster.shape, dtype=bool)
        remaining  = allowed_mask & (~colonised)

        # --- Expansion ---
        if not remaining.any():
            pass  # no new pixels; valuation still runs below on existing marsh
        elif y == 0:
            flat_idx  = np.flatnonzero(remaining)
            suit_w    = np.array([distal_seed_weight.get(int(suit_raster.flat[i]), 0.)
                                  for i in flat_idx], dtype=np.float64)
            combined  = suit_w * elev_w.flat[flat_idx]
            chosen    = weighted_sample_indices(flat_idx, combined, 2, rng)
            yearly_new.flat[chosen] = True
            colonised |= yearly_new
            cohort_year[yearly_new] = cur_year
        else:
            # Lateral expansion
            neigh_count = count_colonised_neighbours(colonised)
            frontier    = (allowed_mask & (~colonised)) & (neigh_count > 0)
            for sclass in [1, 2, 3, 4]:
                rate_m = float(growth_by_suitability.get(sclass, 0.))
                if rate_m <= 0: continue
                cf = frontier & (suit_raster == sclass)
                meter_accum[sclass] += rate_m
                if not cf.any(): continue
                budget = int(np.floor((meter_accum[sclass] / px_size_m) *
                                      spread_pressure_factor))
                if budget <= 0: continue
                fi  = np.flatnonzero(cf)
                ch  = weighted_sample_indices(fi, np.ones(fi.size), budget, rng)
                yearly_new.flat[ch] = True
                used = ch.size
                meter_accum[sclass] = max(0., meter_accum[sclass] -
                    (used * px_size_m / max(spread_pressure_factor, 1e-9)))
            for sclass in [1,2,3,4]:
                meter_accum[sclass] = min(meter_accum[sclass],
                                          growth_by_suitability.get(sclass, 0.) * 2.)

            colonised |= yearly_new
            cohort_year[yearly_new & (cohort_year == 0)] = cur_year

            # Distal seeding
            seeded        = distal_seed_step(colonised, suit_raster, allowed_mask,
                                             distal_seed_weight, germination_probs, rng)
            new_from_seed = seeded & ~yearly_new
            yearly_new   |= seeded
            colonised    |= seeded
            cohort_year[new_from_seed & (cohort_year == 0)] = cur_year

        # --- Pixel-level ecosystem services valuation ---
        col_idx = np.flatnonzero(colonised)
        if col_idx.size > 0:
            # Pre-existing marsh (cohort_year == 0) forced to always be mature
            ages = np.where(
                cohort_year.flat[col_idx] == 0,
                cur_year + PIONEER_AGE,   # always > PIONEER_AGE → mature
                cur_year - cohort_year.flat[col_idx] + 1
            )
            pioneer_mask = ages <= PIONEER_AGE
            mature_mask  = ~pioneer_mask

            rates = np.zeros(col_idx.size, dtype=np.float64)
            n_pio = int(pioneer_mask.sum())
            n_mat = int(mature_mask.sum())
            if n_pio > 0:
                rates[pioneer_mask] = eco_rng.integers(
                    PIONEER_MIN, PIONEER_MAX + 1, size=n_pio).astype(np.float64)
            if n_mat > 0:
                rates[mature_mask]  = eco_rng.integers(
                    MATURE_MIN,  MATURE_MAX  + 1, size=n_mat).astype(np.float64)

            annual_eco_val = float(np.sum(rates * px_area_ha))
        else:
            annual_eco_val = 0.0

        gained_ha  = np.sum(yearly_new) * px_area_ha
        cumulative += gained_ha
        cum_eco    += annual_eco_val

        new_ha[y]       = gained_ha
        cum_ha[y]       = cumulative
        eco_val_rate[y] = annual_eco_val
        eco_val_cum[y]  = cum_eco

        if (y+1) == 1 or (y+1) % 10 == 0 or (y+1) == years:
            log(f"{progress_label} yr {y+1}/{years} | "
                f"new_ha={new_ha[y]:.3f} | cum={cum_ha[y]:.2f} | "
                f"eco_val=£{eco_val_rate[y]:,.0f}/yr | cum_eco=£{eco_val_cum[y]:,.0f}")

    return new_ha, cum_ha, eco_val_rate, eco_val_cum


# Load rasters and vectors (unchanged from v10/v12)

log("Starting saltmarsh nucleation + ecosystem services valuation model")
log(f"Output: {OUT_XLSX}")
log(f"Ecosystem services rates — Pioneer: £{PIONEER_MIN}–£{PIONEER_MAX}/ha/yr  |  "
    f"Mature: £{MATURE_MIN}–£{MATURE_MAX}/ha/yr")

att_df      = read_excel_safely(ATTENUATION_XLSX)
tile_series = att_df.iloc[:, 1].astype(str).str.strip()
upper_s     = pd.to_numeric(att_df.iloc[:, 3], errors="coerce")
ATTENUATION_LOOKUP = (
    pd.DataFrame({"tile_id": tile_series, "band_max": upper_s})
    .dropna().drop_duplicates(subset=["tile_id"], keep="last")
    .set_index("tile_id")["band_max"].to_dict()
)

dtm_files = sorted(set(
    os.path.join(r, f)
    for r, _, fs in os.walk(DTM_FOLDER)
    for f in fs if f.lower().endswith(".tif")
))
if not dtm_files:
    raise FileNotFoundError(f"No .tif files under {DTM_FOLDER}")

with rasterio.open(dtm_files[0]) as s0:
    base_crs = s0.crs
    orig_res = s0.transform.a
out_res = orig_res * RESAMPLE_FACTOR

barrage = gpd.read_file(BARRAGE_SHP)
if barrage.crs != base_crs: barrage = barrage.to_crs(base_crs)
barrage = barrage.explode(index_parts=False).reset_index(drop=True)
barrage["_cx"] = barrage.geometry.centroid.x
barrage = barrage.sort_values("_cx").reset_index(drop=True)
barrage = barrage.drop(columns=["_cx"])
barrage["Barrage_ID"] = np.arange(1, len(barrage)+1)
BARRAGE_NAME_BY_ID = {2:"Cardiff Bay Lagoon", 3:"Cardiff to Weston", 4:"Shoots Barrage"}
barrage["barrage_index"] = barrage["Barrage_ID"]
barrage["Barrage_name"]  = barrage["barrage_index"].map(BARRAGE_NAME_BY_ID).fillna(
    barrage["Barrage_ID"].apply(lambda i: f"barrage_{int(i):02d}"))
barrage_area             = barrage.copy()
barrage_area["geometry"] = barrage_area.geometry.apply(to_polygon)
barrage_area             = barrage_area.dropna(subset=["geometry"])
barrage_area             = barrage_area[barrage_area["barrage_index"].isin([2,3,4])].copy()
geom_by_idx = {int(r["barrage_index"]): r.geometry for _, r in barrage_area.iterrows()}
analysis_geom_by_idx = {
    2: geom_by_idx[2],
    4: geom_by_idx[4],
    3: unary_union([geom_by_idx[3], geom_by_idx[4], geom_by_idx[2]])
}
analysis_name_by_idx = {2:"Cardiff Bay Lagoon", 3:"Cardiff to Weston", 4:"Shoots Barrage"}

sed_gdf = gpd.read_file(SEDIMENT_SHP)
if sed_gdf.crs != base_crs: sed_gdf = sed_gdf.to_crs(base_crs)
sed_gdf["sed_grade"] = sed_gdf[SED_FIELD].astype(str).str.strip().map(SEDIMENT_GRADE).fillna(0).astype("uint8")
sed_shapes = [(g, v) for g, v in zip(sed_gdf.geometry, sed_gdf["sed_grade"])
              if g is not None and not g.is_empty]

marsh_gdf = gpd.read_file(INITIAL_MARSH_SHP)
if marsh_gdf.crs != base_crs: marsh_gdf = marsh_gdf.to_crs(base_crs)

# Shared ecosystem services RNG — separate seed from spatial RNGs so spatial
# results remain comparable to v12 baseline
eco_rng = np.random.default_rng(ECO_SEED)



# Main loop — collect wide-format results

t0 = time.time()
all_rows = []   # each entry = one (scenario × year) wide row

for thickness_m in ATTENUATION_LEVELS_M:
    log("="*80)
    log(f"Attenuation {thickness_m} m")
    suf = f"_{str(thickness_m).replace('.','p')}m"

    tile_slope_files, tile_class_files = [], []

    for tile_num, dtm_path in enumerate(dtm_files, 1):
        tile_id = parse_tile_id(dtm_path)
        if tile_id in ATTENUATION_LOOKUP:
            band_max = float(ATTENUATION_LOOKUP[tile_id])
            band_min = band_max - float(thickness_m)
        else:
            band_min, band_max = DEFAULT_BAND

        with rasterio.open(dtm_path) as src:
            dem    = src.read(1).astype("float32")
            nodata = src.nodata
            if nodata is not None: dem[dem == nodata] = np.nan
            transform = src.transform
            px_x, px_y = transform.a, -transform.e
            band_mask  = (~np.isnan(dem)) & (dem >= band_min) & (dem <= band_max)
            dem_band   = np.where(band_mask, dem, np.nan)
            slope      = compute_slope_percent(dem_band, px_y, px_x, band_mask)
            slope_cls  = slope_class_from_percent(slope, band_mask)

            sp = os.path.join(OUT_DIR, f"_tmp_slope_{tile_id}{suf}.tif")
            cp = os.path.join(OUT_DIR, f"_tmp_class_{tile_id}{suf}.tif")
            with rasterio.open(sp, "w", **{**src.profile, "dtype":"float32",
                                           "nodata":np.float32(np.nan), "count":1}) as d:
                d.write(slope, 1)
            with rasterio.open(cp, "w", **{**src.profile, "dtype":"uint8",
                                           "nodata":255, "count":1}) as d:
                d.write(slope_cls, 1)
            tile_slope_files.append(sp)
            tile_class_files.append(cp)

    slope_mosaic, out_tfm = mosaic_rasters(tile_slope_files,
        os.path.join(OUT_DIR, f"slope_mosaic{suf}.tif"), "float32", np.float32(np.nan), out_res, base_crs)
    class_mosaic, _       = mosaic_rasters(tile_class_files,
        os.path.join(OUT_DIR, f"class_mosaic{suf}.tif"),  "uint8",   255,               out_res, base_crs)

    sed_grade = rasterize(shapes=sed_shapes, out_shape=class_mosaic.shape,
                          transform=out_tfm, fill=0, dtype="uint8")
    suit      = combine_slope_and_sediment_to_suitability(class_mosaic, sed_grade)

    marsh_mask_full = rasterize_geoms_to_match(marsh_gdf, suit.shape, out_tfm)

    px_area_ha = abs(out_tfm.a * out_tfm.e) / 10000.
    px_size_m  = float(abs(out_tfm.a))

    valid_elev = slope_mosaic[np.isfinite(slope_mosaic)]
    mosaic_bmin = float(np.nanmin(valid_elev)) if valid_elev.size > 0 else DEFAULT_BAND[0]
    mosaic_bmax = float(np.nanmax(valid_elev)) if valid_elev.size > 0 else DEFAULT_BAND[1]

    for barrage_index in [2, 3, 4]:
        barrage_name   = analysis_name_by_idx[barrage_index]
        br_geom        = analysis_geom_by_idx[barrage_index]
        br_mask        = rasterize_geom_to_match(br_geom, suit.shape, out_tfm)
        initial_source = marsh_mask_full & br_mask

        inside       = suit[br_mask]
        modelled     = inside[np.isin(inside, [1,2,3,4])]
        max_col_ha   = modelled.size * px_area_ha

        for target_name, allowed_classes in TARGETS:
            allowed = br_mask & np.isin(suit, allowed_classes)

            # Collect results across all N_RUNS for this scenario
            all_new_ha   = np.zeros((N_YEARS, N_RUNS))
            all_cum_ha   = np.zeros((N_YEARS, N_RUNS))
            all_eco_rate = np.zeros((N_YEARS, N_RUNS))
            all_eco_cum  = np.zeros((N_YEARS, N_RUNS))

            for run_num in range(1, N_RUNS + 1):
                label = f"[{barrage_name} | att={thickness_m} | {target_name} | run {run_num}]"
                seed  = hash((thickness_m, barrage_index, target_name, run_num)) % (2**32)

                new_ha, cum_ha, eco_rate, eco_cum = spatial_growth_simulation(
                    suit_raster=suit, allowed_mask=allowed,
                    initial_source_mask=initial_source,
                    dem_band=slope_mosaic,
                    band_min=mosaic_bmin, band_max=mosaic_bmax,
                    px_size_m=px_size_m, px_area_ha=px_area_ha,
                    years=N_YEARS,
                    growth_by_suitability=GROWTH_BY_SUITABILITY,
                    eco_rng=eco_rng,
                    distal_seed_weight=DISTAL_SEED_WEIGHT,
                    germination_probs=GERMINATION_PROBS,
                    spread_pressure_factor=SPREAD_PRESSURE_FACTOR,
                    progress_label=label, seed=seed
                )

                all_new_ha[:,   run_num-1] = new_ha
                all_cum_ha[:,   run_num-1] = cum_ha
                all_eco_rate[:, run_num-1] = eco_rate
                all_eco_cum[:,  run_num-1] = eco_cum

            # Build one wide row per year
            for y in range(N_YEARS):
                row = {
                    "run":           1,   # placeholder — runs are in columns
                    "attenuation":   thickness_m,
                    "model":         MODEL_NAME,
                    "target":        target_name,
                    "barrage_index": barrage_index,
                    "Barrage_name":  barrage_name,
                    "year":          y + 1,
                }
                # new_hectares 1–10
                for i in range(N_RUNS):
                    row[f"new_hectares {i+1}"] = all_new_ha[y, i]
                # New ha nested 1–10
                for i in range(N_RUNS):
                    row[f"New ha nested {i+1}"] = all_new_ha[y, i]
                # New ha Rand 1–10 — blank; user adds RAND formula
                for i in range(N_RUNS):
                    row[f"New ha Rand {i+1}"] = np.nan
                # SE of new_hectares
                row["SE"] = float(np.std(all_new_ha[y, :], ddof=1) /
                                  np.sqrt(N_RUNS)) if N_RUNS > 1 else 0.
                # cumulative 1–10
                for i in range(N_RUNS):
                    row[f"cumulative {i+1}"] = all_cum_ha[y, i]
                # SE of cumulative
                row["SE.1"] = float(np.std(all_cum_ha[y, :], ddof=1) /
                                    np.sqrt(N_RUNS)) if N_RUNS > 1 else 0.
                # Eco val rate 1–10  (£/yr)
                for i in range(N_RUNS):
                    row[f"Eco val rate {i+1}"] = all_eco_rate[y, i]
                # SE of eco val rate
                row["SE.2"] = float(np.std(all_eco_rate[y, :], ddof=1) /
                                    np.sqrt(N_RUNS)) if N_RUNS > 1 else 0.
                # Eco val cum 1–10  (£)
                for i in range(N_RUNS):
                    row[f"Eco val cum {i+1}"] = all_eco_cum[y, i]
                # SE of eco val cum
                row["SE.3"] = float(np.std(all_eco_cum[y, :], ddof=1) /
                                    np.sqrt(N_RUNS)) if N_RUNS > 1 else 0.
                # Max colonisable ha
                row["max_colonisable_ha"] = max_col_ha

                all_rows.append(row)

            log(f"Completed {barrage_name} | att={thickness_m} | {target_name}")

    for p in tile_slope_files + tile_class_files:
        try: os.remove(p)
        except: pass



# Build DataFrame and export to Excel

log("Building output DataFrame...")

nh_cols     = [f"new_hectares {i}"   for i in range(1, N_RUNS+1)]
nested_cols = [f"New ha nested {i}"  for i in range(1, N_RUNS+1)]
rand_cols   = [f"New ha Rand {i}"    for i in range(1, N_RUNS+1)]
cum_cols    = [f"cumulative {i}"     for i in range(1, N_RUNS+1)]
ecor_cols   = [f"Eco val rate {i}"   for i in range(1, N_RUNS+1)]
ecoc_cols   = [f"Eco val cum {i}"    for i in range(1, N_RUNS+1)]

col_order = (
    ["run", "attenuation", "model", "target", "barrage_index", "Barrage_name", "year"] +
    nh_cols + nested_cols + rand_cols + ["SE"] +
    cum_cols + ["SE.1"] +
    ecor_cols + ["SE.2"] +
    ecoc_cols + ["SE.3"] +
    ["max_colonisable_ha"]
)

df_out = pd.DataFrame(all_rows)[col_order]
df_out = df_out.sort_values(
    ["target", "attenuation", "barrage_index", "year"]
).reset_index(drop=True)

log(f"Output shape: {df_out.shape}  (expected 3600 rows × {len(col_order)} cols)")

log(f"Writing to {OUT_XLSX}")
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
    df_out.to_excel(writer, sheet_name="Sheet2_R_tidy", index=False)

log(f"Done in {round(time.time()-t0, 1)} s")
log(f"Ecosystem services RNG seed: {ECO_SEED} — record in methods")
log(f"Valuation basis: Pioneer £{PIONEER_MIN}–£{PIONEER_MAX}/ha/yr | "
    f"Mature £{MATURE_MIN}–£{MATURE_MAX}/ha/yr")
log(f"Source: ~300 ha saltmarsh → £490k–£910k/yr (habitat creation + flood protection)")
log(f"New ha Rand columns are blank — add your RAND formula in Excel")
