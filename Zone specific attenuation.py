import os, time, subprocess
import contextily as cx
from rasterio.warp import calculate_default_transform, reproject
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.features import shapes, rasterize
from shapely.geometry import shape, box, LineString, MultiLineString
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from rasterio.enums import Resampling
import pandas as pd


# ===================== Config =====================
DTM_FOLDER = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\Raster Files\Extracted rasters\DTM"
OUT_DIR    = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\Raster Files\ST69nw\Slope gradient map"
os.makedirs(OUT_DIR, exist_ok=True)

# ===================== UPDATED slope thresholds (percent) =====================
THRESH_OPT_MIN = 1.0   # optimal lower bound (%)
THRESH_OPT_MAX = 4.0   # optimal upper bound (%)
THRESH_SUB_MAX = 7.0   # sub-optimal upper bound (%); unsuitable > this

RESAMPLE_FACTOR = 10

# If Barrage boundaries.shp is LINEWORK, set a buffer width (m). If polygons, set to 0.
BARRAGE_BUFFER_M = 250  # <- set to 0 if your barrage layer is already polygons

# Barrage colours used BOTH in terminal + map
BARRAGE_COLOURS = ["magenta", "yellow", "deepskyblue", "lime", "orange", "red", "cyan", "white"]

# Attenuation levels you want (m). We interpret this as BAND THICKNESS (band_max down to band_max - thickness)
ATTENUATION_LEVELS_M = [0.5, 1.0, 1.5, 2.0]

# Plot map? (Optional; will plot ONLY the last attenuation level to save time)
PLOT_MAP = True

# ===================== Outputs (base names; scenario suffixes added later) =====================
SLOPE_TIF_BASE = os.path.join(OUT_DIR, "slope_percent_band_mosaic")
CLASS_TIF_BASE = os.path.join(OUT_DIR, "slope_class_band_mosaic")
MASK_TIF_BASE  = os.path.join(OUT_DIR, "slope_le7_mask_band_mosaic")   # UPDATED name
SUIT_TIF_BASE  = os.path.join(OUT_DIR, "slope_sediment_suitability_mosaic")
SED_GRADE_TIF  = os.path.join(OUT_DIR, "sediment_grade_mosaic.tif")  # can be reused (same grid)

CLASS_POLY_FILES = {
    1: ("green",  os.path.join(OUT_DIR, "slope_polygons_green.shp")),
    2: ("orange", os.path.join(OUT_DIR, "slope_polygons_orange.shp")),
    3: ("red",    os.path.join(OUT_DIR, "slope_polygons_red.shp")),
}

QGIS_EXE     = r"C:\Program Files\QGIS 3.34.0\bin\qgis.exe"
OPEN_IN_QGIS = True

# ===================== Tile-based elevation bands (from Excel) =====================
ATTENUATION_XLSX = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\Excel\saltmarsh_elevation_stats_by_DTM_tile.xlsx"
DEFAULT_BAND = (-2.0, 0.0)  # fallback only if tile_id missing in Excel (band_min, band_max)

print("\nLoading zone-specific attenuation elevations from:")
print("   ", ATTENUATION_XLSX)

if not os.path.exists(ATTENUATION_XLSX):
    raise FileNotFoundError(f"Excel file not found:\n{ATTENUATION_XLSX}")

att_df = pd.read_excel(ATTENUATION_XLSX, engine="openpyxl")

if att_df.shape[1] < 4:
    raise ValueError(f"Excel must have at least 4 columns (A–D). Found {att_df.shape[1]} columns.")

# Column B (index 1) and Column D (index 3)
zone_series  = att_df.iloc[:, 1].astype(str).str.strip()
upper_series = pd.to_numeric(att_df.iloc[:, 3], errors="coerce")

ATTENUATION_LOOKUP = (
    pd.DataFrame({"tile_id": zone_series, "band_max": upper_series})
      .dropna(subset=["tile_id", "band_max"])
      .drop_duplicates(subset=["tile_id"], keep="last")
      .set_index("tile_id")["band_max"]
      .to_dict()
)

print("\nUsing Excel Column D for attenuation upper elevation (band_max).")
print("Example attenuation bands (these will be recalculated per scenario thickness):")
for zid, band_max in list(sorted(ATTENUATION_LOOKUP.items()))[:10]:
    print(f"  {zid}: upper={band_max:.3f} m OD")

# ============ Barrage boundaries ====================
BARRAGE_SHP = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Barrage boundaries.shp"

# ============ Current saltmarsh extent ==============
SALTMARSH_SHP = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Saltmarsh extent and zonation\Saltmarsh_Extents_and_ZonationPolygon.shp"

# ===================== Sediment data config =====================
SEDIMENT_SHP = r"C:\Users\djb24\OneDrive - Imperial College London\Internship\Project model\QGIS\Sediment composition\Seabed sediment\BGS_250k_SeaBedSediments_WGS84_v3.shp"
SED_FIELD    = "FOLK_D50"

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

# ===================== Discover DTM files =====================
t0 = time.time()
print("\n>>> Discovering DTM tiles...")

dtm_files = []
for root, dirs, files in os.walk(DTM_FOLDER):
    for filename in files:
        if filename.lower().endswith(".tif"):
            dtm_files.append(os.path.join(root, filename))

dtm_files = sorted(set(dtm_files))
if not dtm_files:
    raise FileNotFoundError(f"No .tif files found under: {DTM_FOLDER}")

print(f"Found {len(dtm_files)} DTM tiles:")
for p in dtm_files:
    print("  ", os.path.basename(p))

with rasterio.open(dtm_files[0]) as tmp_src:
    orig_res_x = tmp_src.transform.a
    orig_res_y = -tmp_src.transform.e
    base_crs   = tmp_src.crs

print("\nBase CRS:", base_crs)
print("Original resolution (m):", orig_res_x, orig_res_y)
out_res = orig_res_x * RESAMPLE_FACTOR
print("Final mosaic output resolution (m):", out_res)

# ===================== Mosaic helper =====================
def mosaic_rasters(file_list, out_path, dtype, nodata, res, crs):
    if not file_list:
        raise RuntimeError("No rasters provided for mosaicking.")
    srcs = [rasterio.open(p) for p in file_list]
    mosaic_arr, mosaic_transform = merge(srcs, nodata=nodata, res=res)
    for s in srcs:
        s.close()

    profile = rasterio.open(file_list[0]).profile
    profile.update({
        "height": mosaic_arr.shape[1],
        "width":  mosaic_arr.shape[2],
        "transform": mosaic_transform,
        "dtype": dtype,
        "nodata": nodata,
        "count": 1,
        "crs": crs
    })
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mosaic_arr[0], 1)

    print("  Wrote mosaic:", out_path)
    return mosaic_arr[0], mosaic_transform

# ===================== Load barrage once (for IDs + colours) =====================
if not os.path.exists(BARRAGE_SHP):
    raise FileNotFoundError(f"Barrage shapefile not found:\n{BARRAGE_SHP}")

barrage_master = gpd.read_file(BARRAGE_SHP)
if barrage_master.empty:
    raise RuntimeError("Barrage shapefile contains no features.")

if barrage_master.crs is None:
    raise ValueError("Barrage shapefile has no CRS defined. Define it in QGIS and re-save.")

if barrage_master.crs != base_crs:
    barrage_master = barrage_master.to_crs(base_crs)

barrage_master = barrage_master.explode(index_parts=False).reset_index(drop=True)

# stable west->east IDs + colours
barrage_master["_cx"] = barrage_master.geometry.centroid.x
barrage_master = barrage_master.sort_values("_cx").reset_index(drop=True)
barrage_master["Barrage_ID"] = np.arange(1, len(barrage_master) + 1)
barrage_master["barrage_site"] = barrage_master["Barrage_ID"].apply(lambda i: f"barrage_{int(i):02d}")
barrage_master["Barrage_colour"] = barrage_master["Barrage_ID"].apply(
    lambda i: BARRAGE_COLOURS[(int(i) - 1) % len(BARRAGE_COLOURS)]
)
barrage_master = barrage_master.drop(columns=["_cx"])

# buffer linework -> polygons for area calc (once)
def _to_poly(g):
    if g is None or g.is_empty:
        return None
    if isinstance(g, (LineString, MultiLineString)):
        if BARRAGE_BUFFER_M and BARRAGE_BUFFER_M > 0:
            return g.buffer(BARRAGE_BUFFER_M)
        return None
    return g

barrage_area = barrage_master.copy()
barrage_area["geometry"] = barrage_area.geometry.apply(_to_poly)
barrage_area = barrage_area.dropna(subset=["geometry"]).copy()
barrage_area = barrage_area[~barrage_area.geometry.is_empty].copy()

if barrage_area.empty:
    raise RuntimeError(
        "No usable barrage polygons for area calculation.\n"
        "If your barrage layer is linework, set BARRAGE_BUFFER_M > 0."
    )

print("\nBarrage key (used in ALL scenarios):")
for _, r in barrage_area.iterrows():
    print(f"  {r['barrage_site']}  |  ID={int(r['Barrage_ID'])}  |  colour={r['Barrage_colour']}")

# ===================== Scenario runner =====================
from rasterio.windows import from_bounds, Window

def _clamp_window(win: Window, width: int, height: int) -> Window:
    col_off = max(0, int(np.floor(win.col_off)))
    row_off = max(0, int(np.floor(win.row_off)))
    col_end = min(width,  int(np.ceil(win.col_off + win.width)))
    row_end = min(height, int(np.ceil(win.row_off + win.height)))
    w = max(0, col_end - col_off)
    h = max(0, row_end - row_off)
    return Window(col_off, row_off, w, h)

def run_attenuation_scenario(thickness_m: float):
    """
    thickness_m = 0.5 / 1.0 / 1.5 / 2.0 etc.
    For each tile:
      band_max = Excel Column D
      band_min = band_max - thickness_m
    Then compute slope, classify, mosaic, rasterize sediment, compute combined suitability, and
    output barrage exposure areas (ha) where TOTAL is ONLY pixels with suitability 1–4.
    """
    print("\n" + "="*110)
    print(f">>> SCENARIO: attenuation thickness = {thickness_m:.1f} m  (band_min = band_max - {thickness_m:.1f})")
    print(f">>> Slope classes (%): OPTIMAL={THRESH_OPT_MIN:.1f}–{THRESH_OPT_MAX:.1f} | SUB={0:.1f}–{THRESH_OPT_MIN:.1f} and {THRESH_OPT_MAX:.1f}–{THRESH_SUB_MAX:.1f} | UNSUITABLE>{THRESH_SUB_MAX:.1f}")
    print("="*110)

    # scenario-suffixed outputs
    suf = f"_{str(thickness_m).replace('.','p')}m"
    SLOPE_TIF = SLOPE_TIF_BASE + suf + ".tif"
    CLASS_TIF = CLASS_TIF_BASE + suf + ".tif"
    MASK_TIF  = MASK_TIF_BASE  + suf + ".tif"
    SUIT_TIF  = SUIT_TIF_BASE  + suf + ".tif"

    # per-tile outputs (scenario-specific)
    tile_slope_files = []
    tile_class_files = []
    tile_mask_files  = []

    print("\n>>> Per-tile processing...")
    for dtm_path in dtm_files:
        tile_name = os.path.basename(dtm_path)
        tile_id   = tile_name.split("_")[0]

        if tile_id in ATTENUATION_LOOKUP:
            band_max = float(ATTENUATION_LOOKUP[tile_id])
            band_min = band_max - float(thickness_m)
        else:
            band_min, band_max = DEFAULT_BAND
            print(f"\n⚠️ Tile {tile_id} not found in Excel lookup. Using DEFAULT_BAND {DEFAULT_BAND}.")

        print(f"--- Tile {tile_id} | band {band_min:.3f} to {band_max:.3f} m ---")

        with rasterio.open(dtm_path) as src:
            dem = src.read(1).astype("float32")
            nodata = src.nodata
            if nodata is not None:
                dem[dem == nodata] = np.nan

            transform = src.transform
            px_x = transform.a
            px_y = -transform.e

            mask_band = (dem >= band_min) & (dem <= band_max)
            dem_band  = np.where(mask_band, dem, np.nan)

            dz_dy, dz_dx = np.gradient(dem_band, px_y, px_x)
            slope = 100.0 * np.sqrt(dz_dx**2 + dz_dy**2).astype("float32")
            slope[~mask_band] = np.nan
            slope[np.isinf(slope)] = np.nan

            slope_tile_path = os.path.join(OUT_DIR, f"slope_{tile_id}{suf}.tif")
            slope_profile = src.profile.copy()
            slope_profile.update({"dtype": "float32", "nodata": np.float32(np.nan), "count": 1})
            with rasterio.open(slope_tile_path, "w", **slope_profile) as dst:
                dst.write(slope, 1)
            tile_slope_files.append(slope_tile_path)

            # UPDATED slope classes: 1=optimal, 2=suboptimal, 3=unsuitable
            class_r = np.full(slope.shape, 255, dtype="uint8")
            ok = (~np.isnan(slope)) & mask_band

            class_r[ok & (slope >= THRESH_OPT_MIN) & (slope <= THRESH_OPT_MAX)] = 1
            class_r[ok & (slope < THRESH_OPT_MIN)] = 2
            class_r[ok & (slope > THRESH_OPT_MAX) & (slope <= THRESH_SUB_MAX)] = 2
            class_r[ok & (slope > THRESH_SUB_MAX)] = 3

            class_tile_path = os.path.join(OUT_DIR, f"class_{tile_id}{suf}.tif")
            class_profile = src.profile.copy()
            class_profile.update({"dtype": "uint8", "nodata": 255, "count": 1})
            with rasterio.open(class_tile_path, "w", **class_profile) as dst:
                dst.write(class_r, 1)
            tile_class_files.append(class_tile_path)

            # UPDATED mask: slope <= 7%
            le_mask = np.where(mask_band & ~np.isnan(slope), (slope <= THRESH_SUB_MAX).astype("uint8"), 255)
            mask_tile_path = os.path.join(OUT_DIR, f"mask_le7_{tile_id}{suf}.tif")
            with rasterio.open(mask_tile_path, "w", **class_profile) as dst:
                dst.write(le_mask, 1)
            tile_mask_files.append(mask_tile_path)

    print("\n>>> Mosaicking...")
    slope_mosaic, out_transform = mosaic_rasters(tile_slope_files, SLOPE_TIF, "float32", np.float32(np.nan), out_res, base_crs)
    class_mosaic, _            = mosaic_rasters(tile_class_files, CLASS_TIF, "uint8", 255, out_res, base_crs)
    mask_mosaic, _             = mosaic_rasters(tile_mask_files, MASK_TIF, "uint8", 255, out_res, base_crs)
    print("Unique values in class_mosaic:", np.unique(class_mosaic))

    # ===================== Sediment rasterisation (same grid; compute once per scenario for safety) =====================
    print("\nLoading and rasterizing sediment data...")
    if not os.path.exists(SEDIMENT_SHP):
        raise FileNotFoundError(f"Sediment shapefile not found:\n{SEDIMENT_SHP}")

    sed_gdf = gpd.read_file(SEDIMENT_SHP)
    if sed_gdf.crs != base_crs:
        print("  Reprojecting sediment layer to match CRS:", base_crs)
        sed_gdf = sed_gdf.to_crs(base_crs)

    sed_gdf[SED_FIELD] = sed_gdf[SED_FIELD].astype(str).str.strip()
    sed_gdf["sed_grade"] = sed_gdf[SED_FIELD].map(SEDIMENT_GRADE).fillna(0).astype("uint8")

    shapes_to_burn = [
        (geom, grade)
        for geom, grade in zip(sed_gdf.geometry, sed_gdf["sed_grade"])
        if geom is not None and not geom.is_empty
    ]

    sed_grade_r = rasterize(
        shapes=shapes_to_burn,
        out_shape=slope_mosaic.shape,
        transform=out_transform,
        fill=0,
        dtype="uint8"
    )

    # write sediment grade raster only once (or overwrite; it’s on same grid)
    with rasterio.open(SLOPE_TIF) as src_ref:
        sed_profile = src_ref.profile.copy()
    sed_profile.update({"dtype": "uint8", "nodata": 0, "count": 1})
    with rasterio.open(SED_GRADE_TIF, "w", **sed_profile) as dst:
        dst.write(sed_grade_r, 1)
    print("  Wrote sediment grade raster:", SED_GRADE_TIF)

    # ===================== Combine slope and sediment suitability =====================
    print("\nCombining slope + sediment into suitability...")
    combined_suit = np.full(class_mosaic.shape, 255, dtype="uint8")
    valid = (class_mosaic != 255)

    has_sed    = sed_grade_r > 0
    no_sed     = sed_grade_r == 0
    fine_sed   = (sed_grade_r <= 2)
    coarse_sed = (sed_grade_r > 2)

    # Suitability meaning:
    # 1 = most optimal
    # 2 = good
    # 3 = marginal
    # 4 = least suitable
    combined_suit[valid & has_sed & (class_mosaic == 1) & fine_sed]   = 1
    combined_suit[valid & has_sed & (class_mosaic == 1) & coarse_sed] = 2
    combined_suit[valid & has_sed & (class_mosaic == 2) & fine_sed]   = 2
    combined_suit[valid & has_sed & (class_mosaic == 2) & coarse_sed] = 3
    combined_suit[valid & has_sed & (class_mosaic == 3)]              = 4

    combined_suit[valid & no_sed & (class_mosaic == 1)] = 2
    combined_suit[valid & no_sed & (class_mosaic == 2)] = 3
    combined_suit[valid & no_sed & (class_mosaic == 3)] = 4

    with rasterio.open(SLOPE_TIF) as src_ref:
        suit_profile = src_ref.profile.copy()
    suit_profile.update({"dtype": "uint8", "nodata": 255, "count": 1})
    with rasterio.open(SUIT_TIF, "w", **suit_profile) as dst:
        dst.write(combined_suit, 1)

    print("  Wrote combined suitability raster:", SUIT_TIF)
    print("Unique values in combined_suit:", np.unique(combined_suit))

    # ===================== TERMINAL OUTPUT (HECTARES ONLY; totals must equal sum of S1..S4) =====================
    print("\n>>> Barrage exposure (TOTAL exposed under attenuation model) and suitability partition (ALL IN HECTARES)")
    AREA_CSV = os.path.join(OUT_DIR, f"barrage_exposure_by_suitability_ha{suf}.csv")

    pixel_area_m2 = abs(out_transform.a * out_transform.e)
    pixel_area_ha = pixel_area_m2 / 10000.0

    H, W = combined_suit.shape
    results = []

    for _, feat in barrage_area.iterrows():
        site = str(feat["barrage_site"])
        bid  = int(feat["Barrage_ID"])
        col  = str(feat["Barrage_colour"])
        geom = feat.geometry

        minx, miny, maxx, maxy = geom.bounds
        win = _clamp_window(from_bounds(minx, miny, maxx, maxy, transform=out_transform), W, H)

        if win.width <= 0 or win.height <= 0:
            print(f"  ⚠️ {site}: outside raster extent; skipping")
            continue

        r0, r1 = int(win.row_off), int(win.row_off + win.height)
        c0, c1 = int(win.col_off), int(win.col_off + win.width)

        sub = combined_suit[r0:r1, c0:c1]
        sub_transform = out_transform * rasterio.Affine.translation(c0, r0)

        mask = rasterize(
            [(geom, 1)],
            out_shape=sub.shape,
            transform=sub_transform,
            fill=0,
            dtype="uint8",
            all_touched=True
        ).astype(bool)

        inside = sub[mask]

        # exposed platform ONLY = pixels actually classified under the model (1–4)
        inside_modelled = inside[np.isin(inside, [1, 2, 3, 4])]

        total_pix = int(inside_modelled.size)
        pix1 = int(np.sum(inside_modelled == 1))
        pix2 = int(np.sum(inside_modelled == 2))
        pix3 = int(np.sum(inside_modelled == 3))
        pix4 = int(np.sum(inside_modelled == 4))
        qa_pix = total_pix - (pix1 + pix2 + pix3 + pix4)  # should be 0

        results.append({
            "attenuation_m": thickness_m,
            "barrage_site": site,
            "Barrage_ID": bid,
            "Barrage_colour": col,

            "Total_exposed_ha": total_pix * pixel_area_ha,
            "Suitability_1_ha": pix1 * pixel_area_ha,
            "Suitability_2_ha": pix2 * pixel_area_ha,
            "Suitability_3_ha": pix3 * pixel_area_ha,
            "Suitability_4_ha": pix4 * pixel_area_ha,

            "QA_Total_minus_sum_ha": qa_pix * pixel_area_ha
        })

    df = pd.DataFrame(results)

    if df.empty:
        print("⚠️ No barrage results produced (check barrage geometry and raster overlap).")
    else:
        print("\n--------------------------------------------------------------------------------------------------------------")
        print(f"{'Barrage':<12} {'ID':>3} {'Colour':<12} {'Total_ha':>12} {'S1_ha':>12} {'S2_ha':>12} {'S3_ha':>12} {'S4_ha':>12} {'QA_ha':>10}")
        print("--------------------------------------------------------------------------------------------------------------")

        for _, r in df.iterrows():
            print(
                f"{r['barrage_site']:<12} {int(r['Barrage_ID']):>3} {r['Barrage_colour']:<12} "
                f"{r['Total_exposed_ha']:>12.2f} "
                f"{r['Suitability_1_ha']:>12.2f} "
                f"{r['Suitability_2_ha']:>12.2f} "
                f"{r['Suitability_3_ha']:>12.2f} "
                f"{r['Suitability_4_ha']:>12.2f} "
                f"{r['QA_Total_minus_sum_ha']:>10.4f}"
            )

        print("--------------------------------------------------------------------------------------------------------------")
        df.to_csv(AREA_CSV, index=False)
        print("\n✓ Saved CSV:", AREA_CSV)

    return df, combined_suit, out_transform

# ===================== Run all scenarios + save combined summary =====================
all_rows = []
last_combined_suit = None
last_out_transform = None

for level in ATTENUATION_LEVELS_M:
    df_s, combined_suit_s, out_transform_s = run_attenuation_scenario(level)
    if df_s is not None and not df_s.empty:
        all_rows.append(df_s)
    last_combined_suit = combined_suit_s
    last_out_transform = out_transform_s

if all_rows:
    summary_df = pd.concat(all_rows, ignore_index=True)
    summary_csv = os.path.join(OUT_DIR, "barrage_exposure_by_suitability_ALL_LEVELS_ha.csv")
    summary_df.to_csv(summary_csv, index=False)
    print("\n✓ Saved combined multi-level CSV:", summary_csv)
else:
    print("\n⚠️ No scenario outputs produced.")

print("\n>>> Done in", round(time.time() - t0, 2), "s.")

# ===================== Optional Map preview (plots ONLY the last attenuation level) =====================
if PLOT_MAP and last_combined_suit is not None and last_out_transform is not None:
    print("\nMap preview (last attenuation level only)...")

    # Load vectors for overlay
    barrage_gdf = gpd.read_file(BARRAGE_SHP)
    if barrage_gdf.crs != base_crs:
        barrage_gdf = barrage_gdf.to_crs(base_crs)

    saltmarsh_gdf = None
    if os.path.exists(SALTMARSH_SHP):
        saltmarsh_gdf = gpd.read_file(SALTMARSH_SHP)
        if saltmarsh_gdf.crs != base_crs:
            saltmarsh_gdf = saltmarsh_gdf.to_crs(base_crs)

    # Build DTM tile grid
    print("Building DTM tile grid (outlines + labels) from DTM rasters...")
    tile_boxes = []
    for p in dtm_files:
        tile_name = os.path.basename(p)
        tile_id = tile_name.split("_")[0]
        with rasterio.open(p) as src:
            b = src.bounds
            geom = box(b.left, b.bottom, b.right, b.top)
        tile_boxes.append({"tile_id": tile_id, "tile_name": tile_name, "geometry": geom})
    dtm_grid_gdf = gpd.GeoDataFrame(tile_boxes, crs=base_crs)

    # Reproject raster to EPSG:3857 for basemap plotting
    src_crs = base_crs
    dst_crs = "EPSG:3857"

    src_h, src_w = last_combined_suit.shape
    left, bottom, right, top = rasterio.transform.array_bounds(src_h, src_w, last_out_transform)

    raster_bbox = gpd.GeoDataFrame(geometry=[box(left, bottom, right, top)], crs=base_crs)
    barrage_clipped   = gpd.clip(barrage_gdf, raster_bbox)
    dtm_grid_clipped  = gpd.clip(dtm_grid_gdf, raster_bbox)
    saltmarsh_clipped = gpd.clip(saltmarsh_gdf, raster_bbox) if saltmarsh_gdf is not None else None

    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs, dst_crs, src_w, src_h, left, bottom, right, top
    )

    dst_data = np.full((dst_height, dst_width), 255, dtype="uint8")
    reproject(
        source=last_combined_suit,
        destination=dst_data,
        src_transform=last_out_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest,
    )

    dst_masked = np.ma.masked_equal(dst_data, 255)

    x_min = dst_transform.c
    y_max = dst_transform.f
    x_max = x_min + dst_transform.a * dst_width
    y_min = y_max + dst_transform.e * dst_height
    extent = [x_min, x_max, y_min, y_max]

    barrage_3857   = barrage_clipped.to_crs(dst_crs) if not barrage_clipped.empty else None
    dtm_grid_3857  = dtm_grid_clipped.to_crs(dst_crs) if not dtm_grid_clipped.empty else None
    saltmarsh_3857 = saltmarsh_clipped.to_crs(dst_crs) if (saltmarsh_clipped is not None and not saltmarsh_clipped.empty) else None

    fig, ax = plt.subplots(figsize=(12, 9))

    cmap = ListedColormap(["darkgreen", "limegreen", "orange", "red"])
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    img = ax.imshow(dst_masked, cmap=cmap, norm=norm, interpolation="none", extent=extent, origin="upper")

    try:
        cx.add_basemap(ax, crs=dst_crs, source=cx.providers.Esri.WorldImagery)
    except Exception as e:
        print("  ⚠️ Could not load basemap:", repr(e))

    ax.imshow(dst_masked, cmap=cmap, norm=norm, interpolation="none", extent=extent, origin="upper", alpha=0.8)

    # DTM grid
    if dtm_grid_3857 is not None and not dtm_grid_3857.empty:
        dtm_grid_3857.boundary.plot(ax=ax, linewidth=0.6, color="white", alpha=0.85, label="DTM tiles")
        for _, row in dtm_grid_3857.iterrows():
            c = row.geometry.centroid
            ax.text(
                c.x, c.y, str(row["tile_id"]),
                fontsize=7, ha="center", va="center", color="white",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", edgecolor="none", alpha=0.55)
            )

    # Barrage outlines ONLY (no colour, no labels)
    if barrage_3857 is not None and not barrage_3857.empty:
        barrage_3857.boundary.plot(
            ax=ax,
            linewidth=1.2,
            color="black",
            alpha=0.9,
            label="Barrage boundary"
        )

    # Saltmarsh
    if saltmarsh_3857 is not None and not saltmarsh_3857.empty:
        saltmarsh_3857.boundary.plot(ax=ax, linewidth=0.9, color="cyan", label="Current saltmarsh extent")

    ax.set_title(
        f"Combined Suitability (Slope + Sediment)\nLast scenario plotted: {ATTENUATION_LEVELS_M[-1]} m attenuation band\nSlope: Optimal 1–4%, Sub 0–1% & 4–7%, Unsuitable >7%"
    )
    cbar = fig.colorbar(img, ax=ax, ticks=[1, 2, 3, 4])
    cbar.set_label("Suitability class (1 = Optimal, 4 = Unsuitable)")

    ax.set_xlabel("Web Mercator X")
    ax.set_ylabel("Web Mercator Y")

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="lower right")

    plt.tight_layout()
    plt.show()

# ===================== Open in QGIS (optional) =====================
if OPEN_IN_QGIS and os.path.exists(QGIS_EXE):
    try:
        # Opens the LAST scenario rasters + sediment grade + vectors
        last_suf = f"_{str(ATTENUATION_LEVELS_M[-1]).replace('.','p')}m"
        files_to_open = [
            SLOPE_TIF_BASE + last_suf + ".tif",
            CLASS_TIF_BASE + last_suf + ".tif",
            SUIT_TIF_BASE  + last_suf + ".tif",
            SED_GRADE_TIF,
            BARRAGE_SHP,
            SALTMARSH_SHP
        ]
        subprocess.Popen([QGIS_EXE] + [f for f in files_to_open if os.path.exists(f)])
        print("\nOpening LAST scenario outputs in QGIS…")
    except Exception as e:
        print("Could not open QGIS:", e)
elif OPEN_IN_QGIS:
    print("QGIS not found at:", QGIS_EXE)
    
    