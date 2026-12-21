# Required libraries:
# pip install scikit-image opencv-python-headless numpy scipy rasterio

import os
import json
import time
import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter
from skimage.measure import find_contours, approximate_polygon

# ==========================================
# HIGH-DETAIL VECTOR CONFIGURATION
# ==========================================
ELEVATION_TIF = "elevation_5ft.tif"
HYDRO_TIF = "hydro_mask.tif"
BIOMES_PNG = "biomes.png"
OUTPUT_VECTORS_JSON = "world_vectors.json"

WORK_WIDTH = 8192                  # Full native 8K extraction (4x sharper coves, islands & river bends)
SIMPLIFY_TOLERANCE_PX = 0.55       # Tight tolerance preserves fine coastal crags & narrow peninsulas
MIN_POLYGON_POINTS = 5             # Keeps even the smallest rocky islets

def mask_to_normalized_polygons(
    mask_float,
    level,
    transform_params,
    tolerance_px=0.55,
    is_closed=True,
    fully_connected="low"
):    """
    Extracts high-resolution sub-pixel contours via marching squares, simplifies with
    tight Douglas-Peucker tolerance, and maps into [0.0..1.0] square tile-pyramid space.
    """
    x_off, y_off, scale_x, scale_y = transform_params
    raw_contours = find_contours(
        mask_float,
        level=level,
        fully_connected=fully_connected
    )
    polygons = []

    for cnt in raw_contours:
        if len(cnt) < MIN_POLYGON_POINTS:
            continue
        simp = approximate_polygon(cnt, tolerance=tolerance_px)
        if len(simp) < (4 if is_closed else 3):
            continue

        nx = x_off + (simp[:, 1] * scale_x)
        ny = y_off + (simp[:, 0] * scale_y)

        # 6 decimal places = ~0.016px precision on a 16,384px canvas (zero stair-stepping at 5ft zoom)
        pts = [[round(float(x), 6), round(float(y), 6)] for x, y in zip(nx, ny)]
        polygons.append(pts)

    return polygons

def main():
    t0 = time.time()
    print(f"Loading elevation, hydrology & biome data at high-res ({WORK_WIDTH}px)...")

    with rasterio.open(ELEVATION_TIF) as src:
        orig_h, orig_w = src.height, src.width
        w = min(WORK_WIDTH, orig_w)
        h = int(round(orig_h * (w / orig_w)))
        elev = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear).astype(np.float32)

    with rasterio.open(HYDRO_TIF) as src:
        hydro = src.read(1)
    
    biomes = cv2.imread(BIOMES_PNG, cv2.IMREAD_COLOR)
    if biomes is None:
        raise FileNotFoundError(f"Could not find '{BIOMES_PNG}'.")
    biomes = cv2.resize(biomes, (w, h), interpolation=cv2.INTER_AREA)

    max_dim = float(max(w, h))
    norm_w = w / max_dim
    norm_h = h / max_dim
    x_off = (1.0 - norm_w) * 0.5
    y_off = (1.0 - norm_h) * 0.5
    scale_x = norm_w / float(w)
    scale_y = norm_h / float(h)
    t_params = (x_off, y_off, scale_x, scale_y)

    # Light sub-pixel smoothing removes raster stair-steps while keeping sharp coves
    elev_smooth = gaussian_filter(elev, sigma=0.65)

    print("1/4 Extracting high-detail 0ft coastlines & small islets...")
    coastlines = mask_to_normalized_polygons(elev_smooth, level=0.0, transform_params=t_params, tolerance_px=0.50)
    print(f"    -> {len(coastlines)} coastline polygons extracted.")

    print("2/4 Extracting fine elevation contour terraces (100ft, 300ft, 600ft, 1200ft, 2200ft)...")
    elevation_bands = {}
    for elev_step in [100.0, 300.0, 600.0, 1200.0, 2200.0]:
        polys = mask_to_normalized_polygons(elev_smooth, level=elev_step, transform_params=t_params, tolerance_px=0.75)
        elevation_bands[str(int(elev_step))] = polys
        print(f"    -> {int(elev_step)}ft: {len(polys)} polygons")

    print("3/4 Extracting high-detail vector river channels & tributaries...")
    
    rh, rw = hydro.shape
    rmax = float(max(rw, rh))

    river_params = (
        (1.0 - rw / rmax) * 0.5,
        (1.0 - rh / rmax) * 0.5,
        1.0 / rmax,
        1.0 / rmax
    )

    river_smooth = gaussian_filter(
        (hydro == 1).astype(np.float32),
        sigma=0.35
    )

    rivers = mask_to_normalized_polygons(
        river_smooth,
        level=0.80,
        transform_params=river_params,
        tolerance_px=0.12,
        fully_connected="high"
    )

    del river_smooth, hydro
    
    print(f"    -> {len(rivers)} river polygons extracted.")

    print("4/4 Extracting biome boundaries...")
    hsv = cv2.cvtColor(biomes, cv2.COLOR_BGR2HSV)
    land_f = (elev_smooth >= 0).astype(np.float32)

    is_crimson = (((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] > 45)).astype(np.float32) * land_f
    is_croft = ((hsv[..., 0] >= 22) & (hsv[..., 0] <= 42) & (hsv[..., 1] > 40)).astype(np.float32) * land_f
    is_forest = ((hsv[..., 0] > 42) & (hsv[..., 0] <= 88) & (hsv[..., 1] > 35)).astype(np.float32) * land_f
    is_polar = ((hsv[..., 1] <= 35) & (hsv[..., 2] > 150)).astype(np.float32) * land_f

    biome_vectors = {
        "crimson_stone": mask_to_normalized_polygons(gaussian_filter(is_crimson, 1.2), 0.45, t_params, 1.0),
        "croftlands": mask_to_normalized_polygons(gaussian_filter(is_croft, 1.2), 0.45, t_params, 1.0),
        "forest": mask_to_normalized_polygons(gaussian_filter(is_forest, 1.2), 0.45, t_params, 1.0),
        "polar_salt": mask_to_normalized_polygons(gaussian_filter(is_polar, 1.2), 0.45, t_params, 1.0),
    }
    for b_name, b_polys in biome_vectors.items():
        print(f"    -> {b_name}: {len(b_polys)} polygons")

    payload = {
        "meta": {
            "source_aspect": round(w / float(h), 6),
            "x_off": round(x_off, 6),
            "y_off": round(y_off, 6),
            "norm_w": round(norm_w, 6),
            "norm_h": round(norm_h, 6),
        },
        "coastlines": coastlines,
        "elevation_bands": elevation_bands,
        "rivers": rivers,
        "biomes": biome_vectors,
    }

    with open(OUTPUT_VECTORS_JSON, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_mb = os.path.getsize(OUTPUT_VECTORS_JSON) / (1024 * 1024)
    print(f"Done in {time.time() - t0:.1f}s! Saved high-detail {OUTPUT_VECTORS_JSON} ({size_mb:.2f} MB).")

if __name__ == "__main__":
    main()
