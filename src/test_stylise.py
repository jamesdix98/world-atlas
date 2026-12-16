# Required libraries:
# pip install opencv-python-headless numpy scipy rasterio pillow

import os
import gc
import math
import cv2
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter, map_coordinates

# ==========================================
# CONFIGURATION
# ==========================================
ELEVATION_TIF = "elevation_5ft.tif"
HYDRO_TIF = "hydro_mask.tif"
BIOMES_PNG = "biomes.png"

OUTPUT_FULL_MAP = "world_rendered_base.png"
TILES_BASE_DIR = "tiles/base"
TILES_WATER_DIR = "tiles/water"
TILES_SHADOW_DIR = "tiles/shadows"

TILE_SIZE = 256
MAX_ZOOM = 6               # Zoom 6 = 16,384x16,384 canvas (fits 12,288px width at 1:1 crisp detail)
WARP_STRENGTH_PX = 36.0    # Scaled organic noise displacement along biome borders

# Golden-Hour Disco / Dishonored Stylisation Controls
BASE_BRUSH_RADIUS = 1      # Automatically scales with image resolution (~15px at 12,288px)
PAINTERLY_PASSES = 2
GOLDEN_WARMTH = 1.35
SUN_AZIMUTH_DEG = 250.0
SUN_ALTITUDE_DEG = 20.0
INK_LINE_STRENGTH = 0.34

def generate_noise(shape, sigmas_weights, seed=42):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, dtype=np.float32)
    for sigma, w in sigmas_weights:
        n = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma=sigma, mode="reflect")
        n /= (np.std(n) + 1e-6)
        out += n * w
    return out

def kuwahara_filter(img_bgr, radius=5):
    """Fast integral-image Kuwahara filter for expressive oil-paint brush daubs."""
    img = img_bgr.astype(np.float32)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_sq = gray * gray

    pad = radius
    img_pad = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    g_pad = np.pad(gray, ((pad, pad), (pad, pad)), mode="reflect")
    gsq_pad = np.pad(gray_sq, ((pad, pad), (pad, pad)), mode="reflect")

    h, w, _ = img.shape
    win = radius + 1
    area = float(win * win)

    ii_img = cv2.integral(img_pad)
    ii_g = cv2.integral(g_pad)
    ii_gsq = cv2.integral(gsq_pad)
    del img_pad, g_pad, gsq_pad, gray, gray_sq
    gc.collect()

    def box_sum(ii, y0, x0):
        return (
            ii[y0 + win : y0 + win + h, x0 + win : x0 + win + w]
            - ii[y0 : y0 + h, x0 + win : x0 + win + w]
            - ii[y0 + win : y0 + win + h, x0 : x0 + w]
            + ii[y0 : y0 + h, x0 : x0 + w]
        )

    offsets = [(0, 0), (0, radius), (radius, 0), (radius, radius)]
    means, vars_ = [], []

    for dy, dx in offsets:
        m_bgr = (box_sum(ii_img, dy, dx) / area).astype(np.float32)
        m_g = (box_sum(ii_g, dy, dx) / area).astype(np.float32)
        m_gsq = (box_sum(ii_gsq, dy, dx) / area).astype(np.float32)
        means.append(m_bgr)
        vars_.append(np.maximum(0.0, m_gsq - (m_g * m_g)))

    del ii_img, ii_g, ii_gsq
    best_q = np.argmin(np.stack(vars_, axis=0), axis=0)
    del vars_
    means_stack = np.stack(means, axis=0)
    del means

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out = np.clip(means_stack[best_q, yy, xx], 0, 255).astype(np.uint8)
    del means_stack, best_q, yy, xx
    gc.collect()
    return out

def warp_and_texture_biomes(biomes_bgr, elev, hydro):
    """Applies earthy mineral grading, warm-shifted greens, and rich bloodstained stone."""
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
        warped[..., c] = map_coordinates(biomes_bgr[..., c].astype(np.float32), [wy, wx], order=1)
    del yy, xx, wy, wx, dx, dy
    gc.collect()

    hsv = cv2.cvtColor(np.clip(warped, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    is_green = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85)
    is_red = ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] > 45)

    hsv[is_green, 0] = np.maximum(24.0, hsv[is_green, 0] - 10.0)
    hsv[is_green, 2] *= 0.88

    sat_mult = np.where(is_red, 0.74, 0.52)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_mult, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 0.95 + 14.0, 0, 240)
    warped = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    del hsv
    gc.collect()

    earth_tone = np.array([76.0, 88.0, 96.0], dtype=np.float32)
    earth_w = np.where(is_red, 0.22, 0.32)[..., None]
    warped = warped * (1.0 - earth_w) + earth_tone * earth_w

    clump = generate_noise((h, w), [(7 * scale_f, 0.45), (2.5 * scale_f, 0.35), (0.9 * scale_f, 0.20)], seed=55)
    warped += clump[..., None] * 13.0
    del clump

    gy, gx = np.gradient(elev.astype(np.float32))
    slope_mag = np.hypot(gx, gy) * scale_f
    del gy, gx

    scree_w = np.clip((slope_mag - 14.0) / 18.0, 0.0, 0.50) * land * (~is_red)
    scree_col = np.array([74.0, 86.0, 84.0], dtype=np.float32)
    warped = warped * (1.0 - scree_w[..., None]) + scree_col * scree_w[..., None]

    cliff_w = np.clip((slope_mag - 25.0) / 30.0, 0.0, 0.48) * land
    peak_w = np.clip((elev - 1400.0) / 1800.0, 0.0, 0.42) * land
    rock_w = np.maximum(cliff_w, peak_w)[..., None]

    normal_stone = np.array([92.0, 96.0, 100.0], dtype=np.float32)
    stained_stone = np.array([34.0, 26.0, 74.0], dtype=np.float32)
    stone_col = np.where(is_red[..., None], stained_stone, normal_stone)
    warped = warped * (1.0 - rock_w) + stone_col * rock_w
    del slope_mag, scree_w, cliff_w, peak_w, rock_w

    river_dist = cv2.distanceTransform((hydro != 1).astype(np.uint8), cv2.DIST_L2, 5)
    riparian_w = np.clip(1.0 - (river_dist / (5.0 * scale_f)), 0.0, 0.42) * land * (~is_red)
    riparian_col = np.array([58.0, 92.0, 64.0], dtype=np.float32)
    warped = warped * (1.0 - riparian_w[..., None]) + riparian_col * riparian_w[..., None]

    return np.clip(warped, 0, 255).astype(np.uint8)

def apply_disco_golden_hour(base_bgr, elev):
    """Applies the Disco Elysium / Dishonored painterly pass with golden-hour split toning."""
    h, w, _ = base_bgr.shape
    scale_f = w / 2048.0
    radius = max(4, int(round(BASE_BRUSH_RADIUS * scale_f)))
    land_mask = elev >= 0

    print(f"Applying {PAINTERLY_PASSES} Kuwahara passes (radius={radius}px)...")
    painted_full = base_bgr.copy()
    for _ in range(PAINTERLY_PASSES):
        painted_full = kuwahara_filter(painted_full, radius=radius)

    sea_soft = gaussian_filter(base_bgr.astype(np.float32), sigma=1.2 * scale_f)
    sea_paint = sea_soft * 0.35 + painted_full.astype(np.float32) * 0.65
    p_float = np.where(land_mask[..., None], painted_full.astype(np.float32), sea_paint)
    del painted_full, sea_soft, sea_paint
    gc.collect()

    p_float = np.clip((p_float - 110.0) * 1.12 + 116.0, 0, 255)

    # Golden-Hour Split Toning
    elev_scale = w / 3035.0
    dy, dx = np.gradient(gaussian_filter(elev, sigma=1.3 * elev_scale))
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * (0.15 / elev_scale))
    aspect = np.arctan2(-dx, dy)
    del dy, dx

    sun_alt = math.radians(SUN_ALTITUDE_DEG)
    sun_az = math.radians(SUN_AZIMUTH_DEG)
    raw_shade = np.sin(sun_alt) * np.sin(slope) + np.cos(sun_alt) * np.cos(slope) * np.cos(sun_az - aspect)
    del slope, aspect

    shallow_sea = (~land_mask) & (elev > -2500.0)
    sun_facing = np.clip(raw_shade + 0.15, 0.0, 1.0) ** 1.05
    in_shadow = np.clip(-raw_shade, 0.0, 1.0) ** 1.05
    del raw_shade

    lw = np.where(land_mask, 1.0, np.where(shallow_sea, 0.45, 0.15)) * GOLDEN_WARMTH
    sw = np.where(land_mask, 1.0, 0.30) * GOLDEN_WARMTH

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

def main():
    print("Loading elevation, hydrology, and biome layers...")
    with rasterio.open(ELEVATION_TIF) as src:
        elev = src.read(1).astype(np.float32)

    with rasterio.open(HYDRO_TIF) as src:
        hydro = src.read(1)

    biomes = cv2.imread(BIOMES_PNG, cv2.IMREAD_COLOR)
    if biomes is None:
        raise FileNotFoundError(f"Could not find '{BIOMES_PNG}'.")

    h, w = elev.shape
    scale_f = w / 3035.0
    if biomes.shape[:2] != (h, w):
        print(f"Resizing biomes.png from {biomes.shape[1]}x{biomes.shape[0]} to {w}x{h}...")
        biomes = cv2.resize(biomes, (w, h), interpolation=cv2.INTER_NEAREST)

    print("Applying organic noise-warped biome transitions and terrain textures...")
    base_rgb = warp_and_texture_biomes(biomes, elev, hydro).astype(np.float32)
    del biomes
    gc.collect()

    ocean = elev < 0
    if np.any(ocean):
        near_reef = np.clip(1.0 + (elev / 2400.0), 0.0, 1.0) ** 1.8
        mid_ridge = np.clip(1.0 + (elev / 6500.0), 0.0, 1.0) ** 1.4
        abyss_t = np.clip(1.0 + (elev / 10000.0), 0.0, 1.0) ** 1.3

        currents = generate_noise((h, w), [(45 * scale_f, 0.6), (14 * scale_f, 0.4)], seed=99) * 6.0

        # Lifted base floor (52, 32, 16) prevents the S-curve from crushing the deep sea to black
        base_rgb[ocean, 0] = 52 + abyss_t[ocean] * 48 + mid_ridge[ocean] * 65 + near_reef[ocean] * 55 + currents[ocean]
        base_rgb[ocean, 1] = 32 + abyss_t[ocean] * 28 + mid_ridge[ocean] * 68 + near_reef[ocean] * 92 + currents[ocean] * 0.9
        base_rgb[ocean, 2] = 16 + abyss_t[ocean] * 14 + mid_ridge[ocean] * 28 + near_reef[ocean] * 50 + currents[ocean] * 0.6
        del currents


    micro_dem = elev + generate_noise((h, w), [(2.0 * scale_f, 0.6), (0.8 * scale_f, 0.4)], seed=77) * 18.0
    dy, dx = np.gradient(micro_dem)
    del micro_dem
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * (0.12 / scale_f))
    aspect = np.arctan2(-dx, dy)
    del dy, dx
    raw_shade = np.sin(np.pi / 4) * np.sin(slope) + np.cos(np.pi / 4) * np.cos(slope) * np.cos(
        (315 * np.pi / 180) - aspect
    )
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
    del base_rgb
    gc.collect()

    # Apply the Disco Elysium / Dishonored Golden-Hour Painterly Pass
    final_base = apply_disco_golden_hour(shaded_u8, elev)
    del shaded_u8
    gc.collect()

    prev_w = min(4096, w)
    prev_h = int(round(h * (prev_w / w)))
    cv2.imwrite(OUTPUT_FULL_MAP, cv2.resize(final_base, (prev_w, prev_h), interpolation=cv2.INTER_AREA))
    print(f"Saved stylised preview: {OUTPUT_FULL_MAP}")

    print("Building animated water mask...")
    land_u8 = land_mask.astype(np.uint8)
    coast_cnts, _ = cv2.findContours(land_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    water_bgra = np.zeros((h, w, 4), dtype=np.uint8)
    water_bgra[hydro == 1] = (240, 175, 65, 220)
    surf_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(surf_mask, coast_cnts, -1, 255, max(2, int(round(3 * scale_f))))
    surf_blur = gaussian_filter(surf_mask.astype(np.float32), sigma=1.5 * scale_f)
    water_bgra[surf_blur > 20] = (245, 240, 220, 160)
    del surf_mask, surf_blur
    gc.collect()

    sun_angles = {
        "dawn": (95, 18),
        "noon": (180, 68),
        "dusk": (265, 18),
    }

    print(f"Slicing base & water XYZ tiles (Zoom 0 -> {MAX_ZOOM})...")
    slice_xyz_tiles(final_base, TILES_BASE_DIR, MAX_ZOOM, TILE_SIZE)
    del final_base
    gc.collect()

    slice_xyz_tiles(water_bgra, TILES_WATER_DIR, MAX_ZOOM, TILE_SIZE)
    del water_bgra
    gc.collect()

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

    print("All Zoom 0-6 stylised tiles generated! Run: tar -cf world_tiles.tar tiles/")

if __name__ == "__main__":
    main()
