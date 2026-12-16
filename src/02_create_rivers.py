# Required libraries:
# pip install pypdfium2 opencv-python-headless numpy scipy rasterio scikit-image

import json
import pypdfium2 as pdfium
import cv2
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter
from skimage.morphology import skeletonize

# ==========================================
# CONFIGURATION
# ==========================================
WATER_PDF = "Water.pdf"
ELEVATION_TIF = "elevation_5ft.tif"
CROP_JSON = "master_crop.json"

OUTPUT_LAKES_GEOJSON = "lakes.geojson"
OUTPUT_RIVERS_GEOJSON = "rivers.geojson"
OUTPUT_HYDRO_MASK = "hydro_mask.tif"
OUTPUT_PREVIEW = "preview_hydro.png"

# River & Lake Tuning
RIVER_ACCUMULATION_THRESHOLD = 100         # Lower = more tributaries/streams; Higher = only major rivers
MAX_RIVER_WIDTH_PX = 5.0                   # Widens major rivers near the coast
LAKE_DARKNESS_THRESHOLD = 210              # Captures drawn lakes from water.pdf
MIN_LAKE_AREA_PX = 140                     # Keeps real lakes, ignores tiny background speckles


def extract_lakes_from_pdf(pdf_path, crop_cfg, elev_grid):
    """Extracts only substantial lake polygons from water.pdf inside 0ft land."""
    pdf = pdfium.PdfDocument(pdf_path)
    page = pdf[0]
    width_pts, _ = page.get_size()
    scale = crop_cfg["target_width"] / width_pts
    bitmap = page.render(scale=scale)
    img = np.array(bitmap.to_pil().convert("L"), dtype=np.uint8)
    pdf.close()

    cropped = img[
        crop_cfg["y_min"] : crop_cfg["y_max"],
        crop_cfg["x_min"] : crop_cfg["x_max"]
    ]
    if cropped.shape != elev_grid.shape:
        cropped = cv2.resize(cropped, (elev_grid.shape, elev_grid.shape), interpolation=cv2.INTER_AREA)

    land_mask = (elev_grid >= 0).astype(np.uint8)
    raw = ((cropped < LAKE_DARKNESS_THRESHOLD).astype(np.uint8)) & land_mask

    # Smooth lake shorelines
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    lake_mask = np.zeros_like(raw, dtype=np.uint8)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= MIN_LAKE_AREA_PX:
            lake_mask[labels == lbl] = 1

    return lake_mask

RIVER_ACCUMULATION_THRESHOLD = 180
MAX_RIVER_WIDTH_PX = 5.5


def compute_d8_rivers(elev_grid, lake_mask):
    """
    Simulates continuous, meandering rivers that breach local depressions
    and flow all the way to lakes or the 0ft sea without pooling into dots.
    """
    h, w = elev_grid.shape
    land = elev_grid >= 0

    # Gentle coastal drainage slope + subtle meander noise (kept small so rivers don't trap)
    dist_to_sea = cv2.distanceTransform(land.astype(np.uint8), cv2.DIST_L2, 5)
    rng = np.random.default_rng(108)
    meander = (
        gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma=16) * 4.5
        + gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma=5) * 1.5
    )

    dem = gaussian_filter(elev_grid.astype(np.float32), sigma=2.5) + meander + (dist_to_sea * 0.04)
    dem[~land] = -100.0
    dem[lake_mask > 0] = -10.0

    dirs = [
        (-1, -1, 1.414), (-1, 0, 1.0), (-1, 1, 1.414),
        (0, -1, 1.0),                  (0, 1, 1.0),
        (1, -1, 1.414),  (1, 0, 1.0),  (1, 1, 1.414)
    ]

    padded_dem = np.pad(dem, 1, mode="constant", constant_values=-100.0)
    max_slope = np.zeros((h, w), dtype=np.float32)
    flow_dir = np.full((h, w), -1, dtype=np.int8)

    for idx, (dy, dx, dist) in enumerate(dirs):
        neighbor = padded_dem[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        slope = (dem - neighbor) / dist
        better = land & (lake_mask == 0) & (slope > max_slope)
        max_slope[better] = slope[better]
        flow_dir[better] = idx

    # Any pixel stuck in a minor local pit routes toward the lowest neighbor anyway (pit breaching)
    pit_ys, pit_xs = np.where(land & (lake_mask == 0) & (flow_dir == -1))
    for y, x in zip(pit_ys, pit_xs):
        best_idx = -1
        best_val = 1e9
        for idx, (dy, dx, _) in enumerate(dirs):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and dem[ny, nx] < best_val:
                best_val = dem[ny, nx]
                best_idx = idx
        flow_dir[y, x] = best_idx

    # Accumulate water from peaks to sea level
    acc = np.ones((h, w), dtype=np.float32)
    acc[~land] = 0.0

    land_ys, land_xs = np.where(land & (lake_mask == 0))
    order = np.argsort(-dem[land_ys, land_xs])

    for i in order:
        y, x = int(land_ys[i]), int(land_xs[i])
        d = flow_dir[y, x]
        if d >= 0:
            dy, dx, _ = dirs[d]
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                acc[ny, nx] += acc[y, x]

    river_skel = (acc >= RIVER_ACCUMULATION_THRESHOLD) & land & (lake_mask == 0)
    river_mask = np.zeros((h, w), dtype=np.uint8)

    log_acc = np.zeros_like(acc)
    log_acc[river_skel] = np.log10(acc[river_skel] / RIVER_ACCUMULATION_THRESHOLD + 1.0)
    max_log = max(0.1, float(log_acc.max()))

    rys, rxs = np.where(river_skel)
    for y, x in zip(rys, rxs):
        radius = int(round(1 + (log_acc[y, x] / max_log) * (MAX_RIVER_WIDTH_PX - 1)))
        cv2.circle(river_mask, (int(x), int(y)), max(1, radius // 2), 1, -1)

    river_mask = cv2.GaussianBlur(river_mask.astype(np.float32), (3, 3), 0)
    river_mask = (river_mask > 0.35).astype(np.uint8) & land & (lake_mask == 0)

    return river_mask, acc

def vectorise_hydro(lake_mask, river_mask, acc, elev_grid):
    """Exports lakes as GeoJSON polygons and rivers as GeoJSON LineStrings."""
    lake_contours, _ = cv2.findContours(lake_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lakes = []
    for idx, cnt in enumerate(lake_contours):
        if cv2.contourArea(cnt) < 40:
            continue
        approx = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        ring = [[int(x), int(y)] for x, y in approx]
        ring.append(list(ring))
        lakes.append({
            "type": "Feature",
            "properties": {"id": f"lake_{idx}", "elevation_ft": int(np.median(elev_grid[approx[:, 1], approx[:, 0]]))},
            "geometry": {"type": "Polygon", "coordinates": [ring]}
        })

    skel = skeletonize(river_mask > 0).astype(np.uint8)
    river_contours, _ = cv2.findContours(skel, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rivers = []
    for idx, cnt in enumerate(river_contours):
        if len(cnt) < 8:
            continue
        approx = cv2.approxPolyDP(cnt, 1.0, False).reshape(-1, 2)
        if len(approx) < 2:
            continue
        coords = [[int(x), int(y)] for x, y in approx]
        peak_flow = float(np.max(acc[approx[:, 1], approx[:, 0]]))
        rivers.append({
            "type": "Feature",
            "properties": {"id": f"river_{idx}", "flow_volume": round(peak_flow, 1)},
            "geometry": {"type": "LineString", "coordinates": coords}
        })

    return lakes, rivers


def main():
    with open(CROP_JSON, "r") as f:
        crop_cfg = json.load(f)

    with rasterio.open(ELEVATION_TIF) as src:
        elev_grid = src.read(1)
        profile = src.profile.copy()

    print("Skipping PDF lakes (using pure D8 river networks)...")
    lake_mask = np.zeros_like(elev_grid, dtype=np.uint8)

    print("Simulating D8 hydrological river networks across terrain...")
    river_mask, acc = compute_d8_rivers(elev_grid, lake_mask)

    print("Vectorising lakes & rivers to GeoJSON...")
    lakes, rivers = vectorise_hydro(lake_mask, river_mask, acc, elev_grid)

    with open(OUTPUT_LAKES_GEOJSON, "w") as f:
        json.dump({"type": "FeatureCollection", "features": lakes}, f)
    with open(OUTPUT_RIVERS_GEOJSON, "w") as f:
        json.dump({"type": "FeatureCollection", "features": rivers}, f)

    hydro_raster = np.zeros_like(river_mask, dtype=np.uint8)
    hydro_raster[river_mask > 0] = 1
    hydro_raster[lake_mask > 0] = 2

    profile.update(dtype="uint8", count=1)
    with rasterio.open(OUTPUT_HYDRO_MASK, "w", **profile) as dst:
        dst.write(hydro_raster, 1)

    print(f"Rendering {OUTPUT_PREVIEW}...")
    norm = (elev_grid.astype(np.float32) - elev_grid.min()) / max(1.0, float(elev_grid.max() - elev_grid.min()))
    base = np.stack([(norm * 220 + 25).astype(np.uint8)] * 3, axis=-1)
    base[river_mask > 0] = (230, 140, 30)   # Bright river blue (BGR)
    base[lake_mask > 0] = (170, 80, 15)     # Deep lake blue (BGR)
    cv2.imwrite(OUTPUT_PREVIEW, base)

    print(f"Done! Generated {len(lakes)} lakes and {len(rivers)} natural river branches.")


if __name__ == "__main__":
    main()
