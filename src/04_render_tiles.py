# Required libraries:
# pip install pypdfium2 opencv-python-headless numpy scipy rasterio pillow

import os
import gc
import json
import math
import pypdfium2 as pdfium
import cv2
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt
import sys

BASE_ONLY = "--base-only" in sys.argv

# ==========================================
# CONFIGURATION
# ==========================================
ELEVATION_TIF = "elevation_5ft.tif"
HYDRO_TIF = "hydro_mask.tif"
BIOMES_PNG = "biomes.png"
CROP_JSON = "master_crop.json"

OUTPUT_FULL_MAP = (
    "world_rendered_seam_test.png"
    if BASE_ONLY
    else "world_rendered_final.png"
)

TILES_BASE_DIR = (
    "tiles/base_seam_test"
    if BASE_ONLY
    else "tiles/base"
)
TILES_WATER_DIR = "tiles/water"
TILES_MIST_DIR = "tiles/mist"
TILES_SMOKE_DIR = "tiles/smoke"
TILES_SHADOW_DIR = "tiles/shadows"

MAX_ZOOM = 6               # Zoom 6 = 16,384x16,384 canvas
WARP_STRENGTH_PX = 36.0
FIXED_BRUSH_RADIUS = 5     # Fixed 5px brush radius at full 12K res = crisp, fine oil strokes!

TILE_SIZE = 256
WARP_STRENGTH_PX = 36.0

# Finalized Disco Elysium / Golden-Hour Tuning
BASE_BRUSH_RADIUS = 5
PAINTERLY_PASSES = 2
GOLDEN_WARMTH = 1.35
SUN_AZIMUTH_DEG = 250.0
SUN_ALTITUDE_DEG = 20.0
INK_LINE_STRENGTH = 0.38
OCEAN_CURRENT_STRENGTH = 1.05

def find_smoke_pdf():
    for candidate in ["Smoke.pdf", "Smoke .pdf", "smoke.pdf", "SMOKE.pdf", "smoke_layers.pdf"]:
        if os.path.exists(candidate):
            return candidate
    for fname in os.listdir("."):
        if "smoke" in fname.lower() and fname.lower().endswith(".pdf"):
            return fname
    return "Smoke.pdf"

def cylindrical_gradient(values):
    dy, dx = np.gradient(values)

    dx[:, 0] = (
        values[:, 1] - values[:, -1]
    ) * 0.5

    dx[:, -1] = (
        values[:, 0] - values[:, -2]
    ) * 0.5

    return dy, dx

def generate_noise(shape, sigmas_weights, seed=42):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, dtype=np.float32)
    for sigma, w in sigmas_weights:
        n = gaussian_filter(
            rng.standard_normal(shape).astype(np.float32),
            sigma=sigma,
            mode=("reflect", "wrap")
        )
        n /= (np.std(n) + 1e-6)
        out += n * w
    return out

def kuwahara_filter(img_bgr, radius=5):
    """Low-RAM float32 Kuwahara filter (avoids OpenCV's heavy float64 integral allocations)."""
    img = img_bgr.astype(np.float32)
    gray = (0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2])
    gray_sq = gray * gray

    pad = radius
    b_pad = np.pad(img, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
    b_pad = np.pad(b_pad, ((pad, pad), (0, 0), (0, 0)), mode="reflect")

    g_pad = np.pad(gray, ((0, 0), (pad, pad)), mode="wrap")
    g_pad = np.pad(g_pad, ((pad, pad), (0, 0)), mode="reflect")

    gsq_pad = np.pad(gray_sq, ((0, 0), (pad, pad)), mode="wrap")
    gsq_pad = np.pad(gsq_pad, ((pad, pad), (0, 0)), mode="reflect")
    del img, gray, gray_sq

    h, w, _ = img_bgr.shape
    win = radius + 1
    area = float(win * win)

    # Fast separable box-sum in float32 (uses 1/4th the RAM of cv2.integral!)
    def fast_box_mean(arr2d_or_3d):
        c1 = np.cumsum(arr2d_or_3d, axis=0, dtype=np.float32)
        c1 = np.concatenate([np.zeros_like(c1[:1]), c1], axis=0)
        s1 = c1[win:] - c1[:-win]
        del c1
        c2 = np.cumsum(s1, axis=1, dtype=np.float32)
        del s1
        c2 = np.concatenate([np.zeros_like(c2[:, :1]), c2], axis=1)
        s2 = c2[:, win:] - c2[:, :-win]
        del c2
        return s2 / area

    m_bgr_full = fast_box_mean(b_pad)
    del b_pad
    m_g_full = fast_box_mean(g_pad)
    del g_pad
    m_gsq_full = fast_box_mean(gsq_pad)
    del gsq_pad
    var_full = np.maximum(0.0, m_gsq_full - (m_g_full * m_g_full))
    del m_g_full, m_gsq_full

    offsets = [(0, 0), (0, radius), (radius, 0), (radius, radius)]
    vars_ = np.stack([var_full[dy : dy + h, dx : dx + w] for dy, dx in offsets], axis=0)
    best_q = np.argmin(vars_, axis=0)
    del vars_, var_full

    means_ = np.stack([m_bgr_full[dy : dy + h, dx : dx + w] for dy, dx in offsets], axis=0)
    del m_bgr_full

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out = np.clip(means_[best_q, yy, xx], 0, 255).astype(np.uint8)
    del means_, best_q, yy, xx
    return out

def kuwahara_tiled(img_bgr, radius=5, num_strips=16):
    """Runs kuwahara_filter in 16 thin strips (<120MB peak RAM at 12K resolution)."""
    h, w, _ = img_bgr.shape
    out = np.empty_like(img_bgr)
    pad = radius * 3
    strip_h = math.ceil(h / num_strips)

    for i in range(num_strips):
        y0 = i * strip_h
        y1 = min(h, (i + 1) * strip_h)
        if y0 >= y1:
            break
        sy0 = max(0, y0 - pad)
        sy1 = min(h, y1 + pad)

        filtered = kuwahara_filter(img_bgr[sy0:sy1], radius=radius)
        out[y0:y1] = filtered[(y0 - sy0):(y1 - sy0)]
        del filtered
        gc.collect()

    return out

def warp_and_texture_biomes(biomes_bgr, elev, hydro):
    h, w, _ = biomes_bgr.shape
    scale_f = w / 3035.0
    land = elev >= 0

    dx = generate_noise((h, w), [(26 * scale_f, 0.6), (8 * scale_f, 0.3), (3 * scale_f, 0.1)], seed=11) * WARP_STRENGTH_PX
    dy = generate_noise((h, w), [(26 * scale_f, 0.6), (8 * scale_f, 0.3), (3 * scale_f, 0.1)], seed=22) * WARP_STRENGTH_PX

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    wy = np.clip(yy + dy, 0, h - 1)
    wx = np.mod(xx + dx, w)

    warped = np.zeros_like(biomes_bgr, dtype=np.float32)
    for c in range(3):
        warped[..., c] = map_coordinates(
            biomes_bgr[..., c].astype(np.float32),
            [wy, wx],
            order=1,
            mode="grid-wrap"
        )    
    del yy, xx, wy, wx, dx, dy
    gc.collect()

    hsv = cv2.cvtColor(np.clip(warped, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    is_green = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85)
    is_red = ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] > 45)

    hsv[is_green, 0] = np.maximum(24.0, hsv[is_green, 0] - 10.0)
    hsv[is_green, 2] *= 0.88

    sat_mult = np.where(is_red, 0.44, 0.52)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_mult, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 0.94 + 14.0, 0, 240)
    warped = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    del hsv
    gc.collect()

    earth_tone = np.array([76.0, 88.0, 96.0], dtype=np.float32)
    earth_w = np.where(is_red, 0.34, 0.32)[..., None]
    warped = warped * (1.0 - earth_w) + earth_tone * earth_w

    clump = generate_noise((h, w), [(7 * scale_f, 0.45), (2.5 * scale_f, 0.35), (0.9 * scale_f, 0.20)], seed=55)
    warped += clump[..., None] * 13.0
    del clump

    gy, gx = cylindrical_gradient(elev.astype(np.float32))
    slope_mag = np.hypot(gx, gy) * scale_f
    del gy, gx

    scree_w = np.clip((slope_mag - 14.0) / 18.0, 0.0, 0.50) * land * (~is_red)
    scree_col = np.array([74.0, 86.0, 84.0], dtype=np.float32)
    warped = warped * (1.0 - scree_w[..., None]) + scree_col * scree_w[..., None]

    cliff_w = np.clip((slope_mag - 25.0) / 30.0, 0.0, 0.48) * land
    peak_w = np.clip((elev - 1400.0) / 1800.0, 0.0, 0.42) * land
    rock_w = np.maximum(cliff_w, peak_w)[..., None]

    normal_stone = np.array([92.0, 96.0, 100.0], dtype=np.float32)
    stained_stone = np.array([46.0, 42.0, 72.0], dtype=np.float32)
    stone_col = np.where(is_red[..., None], stained_stone, normal_stone)
    warped = warped * (1.0 - rock_w) + stone_col * rock_w
    del slope_mag, scree_w, cliff_w, peak_w, rock_w

    river_dist = cv2.distanceTransform((hydro != 1).astype(np.uint8), cv2.DIST_L2, 5)
    riparian_w = np.clip(1.0 - (river_dist / (5.0 * scale_f)), 0.0, 0.42) * land * (~is_red)
    riparian_col = np.array([58.0, 92.0, 64.0], dtype=np.float32)
    warped = warped * (1.0 - riparian_w[..., None]) + riparian_col * riparian_w[..., None]

    return np.clip(warped, 0, 255).astype(np.uint8)

def extrapolate_border_fast(img_bgr, mask_bool, pad_px=12):
    """Pushes masked colors outward by pad_px using morphological dilation (<5MB RAM vs 2.5GB EDT)."""
    out = img_bgr.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cur_mask = mask_bool.astype(np.uint8)
    for _ in range(pad_px):
        dilated_mask = cv2.dilate(cur_mask, k)
        ring = (dilated_mask > 0) & (cur_mask == 0)
        if not np.any(ring):
            break
        dilated_img = cv2.dilate(out, k)
        out[ring] = dilated_img[ring]
        cur_mask = dilated_mask
    return out

def apply_clipped_disco_golden_hour(shaded_u8, elev):
    h, w, _ = shaded_u8.shape
    scale_f = w / 2048.0
    radius = FIXED_BRUSH_RADIUS
    land_mask = elev >= 0

    # 1. Paint LAND with zero-RAM border extrapolation
    land_paint = extrapolate_border_fast(shaded_u8, land_mask, pad_px=radius * 2 + 2)
    for _ in range(PAINTERLY_PASSES):
        land_paint = kuwahara_tiled(land_paint, radius=radius, num_strips=12)

    # 2. Paint SEA with zero-RAM border extrapolation
    sea_paint = extrapolate_border_fast(shaded_u8, ~land_mask, pad_px=radius * 2 + 2)
    for _ in range(PAINTERLY_PASSES):
        sea_paint = kuwahara_tiled(sea_paint, radius=radius, num_strips=12)

    # 3. Composite in-place
    p_float = np.where(land_mask[..., None], land_paint, sea_paint).astype(np.float32)
    del land_paint, sea_paint
    gc.collect()

    p_float = np.clip((p_float - 112.0) * 1.12 + 118.0, 0, 255)

    elev_scale = w / 3035.0
    dy, dx = cylindrical_gradient(
        gaussian_filter(
            elev,
            sigma=1.3 * elev_scale,
            mode=("reflect", "wrap")
        )
    )
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * (0.15 / elev_scale))
    aspect = np.arctan2(-dx, dy)
    del dy, dx

    sun_alt = math.radians(SUN_ALTITUDE_DEG)
    sun_az = math.radians(SUN_AZIMUTH_DEG)
    raw_shade = np.sin(sun_alt) * np.sin(slope) + np.cos(sun_alt) * np.cos(slope) * np.cos(sun_az - aspect)
    del slope, aspect

    shallow_sea = (~land_mask) & (elev > -3500.0)
    sun_facing = np.clip(raw_shade + 0.15, 0.0, 1.0) ** 1.05
    in_shadow = np.clip(-raw_shade, 0.0, 1.0) ** 1.05
    del raw_shade

    lw = np.where(land_mask, 1.0, np.where(shallow_sea, 0.55, 0.20)) * GOLDEN_WARMTH
    sw = np.where(land_mask, 1.0, 0.35) * GOLDEN_WARMTH

    p_float[..., 0] -= sun_facing * 26.0 * lw
    p_float[..., 1] += sun_facing * 16.0 * lw
    p_float[..., 2] += sun_facing * 42.0 * lw

    p_float[..., 0] += in_shadow * 22.0 * sw
    p_float[..., 1] -= in_shadow * 4.0 * sw
    p_float[..., 2] += in_shadow * 12.0 * sw
    del sun_facing, in_shadow, lw, sw

    out = np.clip(p_float, 0, 255).astype(np.uint8)
    del p_float
    gc.collect()

    if INK_LINE_STRENGTH > 0:
        gray_land = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        edges = (cv2.Canny(gray_land, 48, 135).astype(np.float32) / 255.0) * land_mask
        ink_mask = gaussian_filter(edges, sigma=0.65 * scale_f) * (INK_LINE_STRENGTH * 0.85)
        del gray_land, edges

        coast_cnts, _ = cv2.findContours(land_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shore_canvas = out.copy()
        line_thick = max(1, int(round(1.2 * scale_f)))
        cv2.drawContours(shore_canvas, coast_cnts, -1, (22, 18, 28), line_thick, lineType=cv2.LINE_AA)
        out = cv2.addWeighted(out, 1.0 - INK_LINE_STRENGTH, shore_canvas, INK_LINE_STRENGTH, 0)
        del shore_canvas

        ink_col = np.array([26.0, 20.0, 32.0], dtype=np.float32)
        out = np.clip(out.astype(np.float32) * (1.0 - ink_mask[..., None]) + ink_col * ink_mask[..., None], 0, 255).astype(np.uint8)
        del ink_mask
        gc.collect()

    return out


def build_mist_bgra(elev, scale_f):
    h, w = elev.shape
    land_u8 = (elev >= 0).astype(np.uint8)
    dist_offshore = cv2.distanceTransform(1 - land_u8, cv2.DIST_L2, 5)
    dist_inland = cv2.distanceTransform(land_u8, cv2.DIST_L2, 5)

    coast_band = np.exp(-((dist_offshore / (46.0 * scale_f)) ** 2)) * np.exp(-((dist_inland / (18.0 * scale_f)) ** 2))
    del dist_offshore, dist_inland
    fog_noise = generate_noise((h, w), [(45 * scale_f, 0.55), (18 * scale_f, 0.30), (6 * scale_f, 0.15)], seed=303)
    fog_patches = np.clip((fog_noise + 0.32) * 1.15, 0.0, 1.0)
    del fog_noise

    alpha_u8 = np.clip(coast_band * fog_patches * 255.0 * 0.42, 0, 210).astype(np.uint8)
    del coast_band, fog_patches

    painted = kuwahara_filter(np.stack([alpha_u8] * 3, axis=-1), radius=max(3, int(round(3 * (w / 2048.0)))))
    del alpha_u8

    mist_bgra = np.zeros((h, w, 4), dtype=np.uint8)
    mist_bgra[..., 0] = 225
    mist_bgra[..., 1] = 232
    mist_bgra[..., 2] = 242
    mist_bgra[..., 3] = np.clip(painted[..., 0].astype(np.float32) * 0.62, 0, 160).astype(np.uint8)
    return mist_bgra

def build_smoke_bgra(crop_cfg, target_shape, scale_f):
    h, w = target_shape
    smoke_path = find_smoke_pdf()
    if not os.path.exists(smoke_path):
        print("Note: Smoke.pdf not found—skipping static smoke tile layer.")
        return np.zeros((h, w, 4), dtype=np.uint8)

    print(f"Extracting painterly smoke layer from '{smoke_path}'...")
    render_w = 2560 #4096
    ratio = render_w / float(crop_cfg["target_width"])

    pdf = pdfium.PdfDocument(smoke_path)
    page = pdf[0]
    width_pts, _ = page.get_size()
    bitmap = page.render(scale=(render_w / width_pts))
    img = np.array(bitmap.to_pil().convert("L"), dtype=np.uint8)
    pdf.close()

    y0 = int(round(crop_cfg["y_min"] * ratio))
    y1 = int(round(crop_cfg["y_max"] * ratio))
    x0 = int(round(crop_cfg["x_min"] * ratio))
    x1 = int(round(crop_cfg["x_max"] * ratio))
    cropped = cv2.resize(img[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    del img

    raw_smoke = np.clip((252.0 - cropped) / 48.0, 0.0, 1.0)
    del cropped

    wisp_noise = generate_noise((h, w), [(14 * scale_f, 0.6), (5 * scale_f, 0.4)], seed=616)
    textured_smoke = np.clip(raw_smoke * (0.78 + wisp_noise * 0.32), 0.0, 1.0)
    del raw_smoke, wisp_noise

    smoke_u8 = np.clip(gaussian_filter(textured_smoke, sigma=1.4 * scale_f) * 235.0, 0, 255).astype(np.uint8)
    del textured_smoke

    painted = kuwahara_filter(np.stack([smoke_u8] * 3, axis=-1), radius=max(2, int(round(2 * (w / 2048.0)))))
    del smoke_u8

    soft_alpha = gaussian_filter(painted[..., 0].astype(np.float32), sigma=1.1 * scale_f)
    del painted

    smoke_bgra = np.zeros((h, w, 4), dtype=np.uint8)
    smoke_bgra[..., 0] = 202
    smoke_bgra[..., 1] = 206
    smoke_bgra[..., 2] = 214
    smoke_bgra[..., 3] = np.clip(soft_alpha * 0.72, 0, 185).astype(np.uint8)
    return smoke_bgra

def compute_raymarched_shadow(elev, azimuth_deg, sun_altitude_deg, max_dist_px=260):
    h, w = elev.shape
    work_w = min(4096, w)
    scale_f = work_w / w
    work_h = int(round(h * scale_f))

    elev_small = cv2.resize(elev, (work_w, work_h), interpolation=cv2.INTER_AREA)
    az_rad = math.radians(azimuth_deg)
    step_x = math.sin(az_rad)
    step_y = -math.cos(az_rad)
    tan_alt = math.tan(math.radians(sun_altitude_deg))

    z_scaled = np.maximum(elev_small, 0.0) * (0.25 * scale_f)
    shadow = np.zeros((work_h, work_w), dtype=np.float32)

    yy, xx = np.meshgrid(np.arange(work_h, dtype=np.float32), np.arange(work_w, dtype=np.float32), indexing="ij")
    scaled_dist = int(round(max_dist_px * scale_f))

    for d in range(2, scaled_dist, 3):
        sx = np.mod(xx + step_x * d, work_w).astype(np.int32)
        sy = np.clip(yy + step_y * d, 0, work_h - 1).astype(np.int32)
        blocker_h = z_scaled[sy, sx] - (d * tan_alt)
        shadow = np.maximum(shadow, np.clip((blocker_h - z_scaled) * 0.15, 0.0, 1.0))

    return cv2.resize(gaussian_filter(shadow, sigma=1.8), (w, h), interpolation=cv2.INTER_LINEAR)

def slice_xyz_tiles(image_bgra, out_dir, max_zoom, tile_size=256):
    h, w = image_bgra.shape[:2]
    full_size = tile_size * (2 ** max_zoom)

    scale = full_size / max(w, h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image_bgra, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((full_size, full_size, image_bgra.shape[2]), dtype=np.uint8)
    y_off = (full_size - new_h) // 2
    x_off = (full_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    del resized
    gc.collect()

    for z in range(max_zoom, -1, -1):
        grid_count = 2 ** z
        z_size = tile_size * grid_count
        z_img = canvas if z == max_zoom else cv2.resize(canvas, (z_size, z_size), interpolation=cv2.INTER_AREA)

        for tx in range(grid_count):
            tile_folder = os.path.join(out_dir, str(z), str(tx))
            os.makedirs(tile_folder, exist_ok=True)
            for ty in range(grid_count):
                tile = z_img[
                    ty * tile_size : (ty + 1) * tile_size,
                    tx * tile_size : (tx + 1) * tile_size
                ]
                cv2.imwrite(os.path.join(tile_folder, f"{ty}.png"), tile)

def blend_ocean_seam(image, elev, fraction=0.01):
    h, w = elev.shape

    band = min(
        max(2, int(round(w * fraction))),
        w // 2
    )

    if band < 2:
        return image

    for d in range(band):
        left = d
        right = w - 1 - d

        mask = (
            (elev[:, left] < 0) &
            (elev[:, right] < 0)
        )

        weight = 0.25 * (
            1.0 + np.cos(np.pi * d / (band - 1))
        )

        a = image[mask, left].astype(np.float32)
        b = image[mask, right].astype(np.float32)

        image[mask, left] = np.rint(
            a * (1.0 - weight) + b * weight
        ).astype(np.uint8)

        image[mask, right] = np.rint(
            b * (1.0 - weight) + a * weight
        ).astype(np.uint8)

    return image

def main():
    print("Loading elevation, hydrology, and biome layers...")
    with rasterio.open(ELEVATION_TIF) as src:
        elev = src.read(1).astype(np.float32)

    with rasterio.open(HYDRO_TIF) as src:
        hydro = src.read(1)

    with open(CROP_JSON, "r") as f:
        crop_cfg = json.load(f)

    biomes = cv2.imread(BIOMES_PNG, cv2.IMREAD_COLOR)
    if biomes is None:
        raise FileNotFoundError(f"Could not find '{BIOMES_PNG}'.")

    h, w = elev.shape
    scale_f = w / 3035.0
    if biomes.shape[:2] != (h, w):
        biomes = cv2.resize(biomes, (w, h), interpolation=cv2.INTER_NEAREST)

    print("Applying organic noise-warped biome transitions...")
    base_rgb = warp_and_texture_biomes(biomes, elev, hydro).astype(np.float32)
    del biomes
    gc.collect()

    ocean = elev < 0
    if np.any(ocean):
        near_reef = np.clip(1.0 + (elev / 1200.0), 0.0, 1.0) ** 2.2
        sunken_shelf = np.clip(1.0 + (elev / 4800.0), 0.0, 1.0) ** 1.5
        abyss_t = np.clip(1.0 + (elev / 9500.0), 0.0, 1.0) ** 1.3

        base_rgb[ocean, 0] = 48 + abyss_t[ocean] * 44 + sunken_shelf[ocean] * 54 + near_reef[ocean] * 36
        base_rgb[ocean, 1] = 28 + abyss_t[ocean] * 24 + sunken_shelf[ocean] * 52 + near_reef[ocean] * 56
        base_rgb[ocean, 2] = 14 + abyss_t[ocean] * 12 + sunken_shelf[ocean] * 24 + near_reef[ocean] * 32
        del near_reef, sunken_shelf, abyss_t

    micro_dem = elev + generate_noise((h, w), [(2.0 * scale_f, 0.6), (0.8 * scale_f, 0.4)], seed=77) * 18.0
    dy, dx = cylindrical_gradient(micro_dem)
    del micro_dem
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * (0.12 / scale_f))
    aspect = np.arctan2(-dx, dy)
    del dy, dx
    raw_shade = np.sin(np.pi / 4) * np.sin(slope) + np.cos(np.pi / 4) * np.cos(slope) * np.cos((315 * np.pi / 180) - aspect)
    del slope, aspect

    land_mask = elev >= 0
    land_shade = np.clip(0.55 + raw_shade * 0.48, 0.58, 1.15)
    ocean_shade = np.clip(0.92 + raw_shade * 0.09, 0.85, 1.04)
    shade = np.where(land_mask, land_shade, ocean_shade)
    base_rgb *= shade[..., None]
    del raw_shade, land_shade, ocean_shade, shade

    river_px = (hydro == 1)
    river_col = np.array([128.0, 102.0, 64.0], dtype=np.float32)
    base_rgb[river_px] = base_rgb[river_px] * 0.25 + river_col * 0.75

    shaded_u8 = np.clip(base_rgb, 0, 255).astype(np.uint8)
    del base_rgb, river_px
    gc.collect()

    print("Applying Disco Elysium / Golden-Hour painterly brushwork...")
    final_base = apply_clipped_disco_golden_hour(shaded_u8, elev)
    del shaded_u8
    gc.collect()

    if np.any(ocean) and OCEAN_CURRENT_STRENGTH > 0:
        deep_zone = np.clip((-elev - 2600.0) / 5500.0, 0.0, 1.0) ** 1.2
        plumes = generate_noise((h, w), [(85 * scale_f, 0.6), (32 * scale_f, 0.4)], seed=777)
        current = deep_zone * np.clip((plumes + 0.25) * 0.85, 0.0, 1.0)
        current /= (float(np.percentile(current[ocean], 99.0)) + 1e-6)
        current = np.clip(current, 0.0, 1.0) * OCEAN_CURRENT_STRENGTH

        fb = final_base.astype(np.float32)
        fb[ocean, 0] += current[ocean] * 22.0
        fb[ocean, 1] += current[ocean] * 34.0
        fb[ocean, 2] += current[ocean] * 8.0
        sea_u8 = np.clip(fb, 0, 255).astype(np.uint8)
        del fb, deep_zone, plumes, current
        gc.collect()

        sea_painted = kuwahara_tiled(sea_u8, radius=FIXED_BRUSH_RADIUS, num_strips=16)
        del sea_u8
        sea_glazed = cv2.addWeighted(final_base, 0.45, sea_painted, 0.55, 0)
        del sea_painted
        final_base = np.where(ocean[..., None], sea_glazed, final_base)
        del sea_glazed
        gc.collect()

    print("Blending cylindrical ocean seam...")

    final_base = blend_ocean_seam(
        final_base,
        elev,
        fraction=0.01
    )

    prev_h = int(round(h * (prev_w / w)))
    cv2.imwrite(OUTPUT_FULL_MAP, cv2.resize(final_base, (prev_w, prev_h), interpolation=cv2.INTER_AREA))
    print(f"Saved preview: {OUTPUT_FULL_MAP}")

    print(f"Slicing base XYZ tiles (Zoom 0 -> {MAX_ZOOM})...")
    slice_xyz_tiles(final_base, TILES_BASE_DIR, MAX_ZOOM, TILE_SIZE)
    del final_base
    gc.collect()

    if BASE_ONLY:
        print("Seam-corrected terrain completed!")
        return

    print("Building & slicing animated water flow tiles...")
    land_u8 = land_mask.astype(np.uint8)
    coast_cnts, _ = cv2.findContours(land_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    del land_u8
    water_bgra = np.zeros((h, w, 4), dtype=np.uint8)
    water_bgra[hydro == 1] = (240, 175, 65, 220)
    del hydro
    gc.collect()

    surf_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(surf_mask, coast_cnts, -1, 255, max(2, int(round(3 * scale_f))))
    surf_blur = gaussian_filter(surf_mask.astype(np.float32), sigma=1.5 * scale_f)
    water_bgra[surf_blur > 20] = (245, 240, 220, 160)
    del surf_mask, surf_blur, coast_cnts
    slice_xyz_tiles(water_bgra, TILES_WATER_DIR, MAX_ZOOM, TILE_SIZE)
    del water_bgra
    gc.collect()

    print("Building & slicing painterly coastal mist tiles...")
    mist_bgra = build_mist_bgra(elev, scale_f)
    slice_xyz_tiles(mist_bgra, TILES_MIST_DIR, MAX_ZOOM, TILE_SIZE)
    del mist_bgra
    gc.collect()

    print("Building & slicing painterly smoke tiles...")
    smoke_bgra = build_smoke_bgra(crop_cfg, (h, w), scale_f)
    slice_xyz_tiles(smoke_bgra, TILES_SMOKE_DIR, MAX_ZOOM, TILE_SIZE)
    del smoke_bgra
    gc.collect()

    sun_angles = {
        "dawn": (95, 18),
        "noon": (180, 68),
        "dusk": (265, 18),
    }

    for period, (az, alt) in sun_angles.items():
        print(f"Ray-marching {period} mountain shadows (azimuth={az}°, altitude={alt}°)...")
        sh = compute_raymarched_shadow(elev, az, alt)
        sh_bgra = np.zeros((h, w, 4), dtype=np.uint8)
        sh_bgra[..., 0] = 25
        sh_bgra[..., 1] = 12
        sh_bgra[..., 2] = 10
        sh_bgra[..., 3] = np.clip(sh * 195.0, 0, 195).astype(np.uint8)
        slice_xyz_tiles(sh_bgra, os.path.join(TILES_SHADOW_DIR, period), MAX_ZOOM, TILE_SIZE)
        del sh, sh_bgra
        gc.collect()

    print("All Zoom 0-6 tiles (base, water, mist, smoke, shadows) generated! Run: tar -cf world_tiles.tar tiles/")

if __name__ == "__main__":
    main()
