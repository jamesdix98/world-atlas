# Required libraries:
# pip install opencv-python-headless numpy scipy rasterio pillow

import gc
import math
import time
import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt

# ==========================================
# FINAL PROOF-OF-CONCEPT CLEAN BASE
# ==========================================
ELEVATION_TIF = "elevation_5ft.tif"
HYDRO_TIF = "hydro_mask.tif"
BIOMES_PNG = "biomes.png"
OUTPUT_CLEAN_BASE = "world_clean_base.png"

RENDER_WIDTH = 4096                # Fast 4K proof-of-concept (set to 12288 when ready for final tiles)
WARP_STRENGTH_PX = 24.0

BASE_BRUSH_RADIUS = 5
PAINTERLY_PASSES = 2
GOLDEN_WARMTH = 1.35
SUN_AZIMUTH_DEG = 250.0
SUN_ALTITUDE_DEG = 20.0
INK_LINE_STRENGTH = 0.38
OCEAN_CURRENT_STRENGTH = 1.05      # Pure cerulean-teal thermal currents

def generate_noise(shape, sigmas_weights, seed=42):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, dtype=np.float32)
    for sigma, w in sigmas_weights:
        n = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma=sigma, mode="reflect")
        n /= (np.std(n) + 1e-6)
        out += n * w
    return out

def kuwahara_filter(img_bgr, radius=5):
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

    means, vars_ = [], []
    for dy, dx in [(0, 0), (0, radius), (radius, 0), (radius, radius)]:
        means.append((box_sum(ii_img, dy, dx) / area).astype(np.float32))
        mg = (box_sum(ii_g, dy, dx) / area).astype(np.float32)
        mgsq = (box_sum(ii_gsq, dy, dx) / area).astype(np.float32)
        vars_.append(np.maximum(0.0, mgsq - mg * mg))

    del ii_img, ii_g, ii_gsq
    best_q = np.argmin(np.stack(vars_, axis=0), axis=0)
    means_stack = np.stack(means, axis=0)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out = np.clip(means_stack[best_q, yy, xx], 0, 255).astype(np.uint8)
    del means_stack, best_q, yy, xx, vars_, means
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
        warped[..., c] = map_coordinates(biomes_bgr[..., c].astype(np.float32), [wy, wx], order=1)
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
    stained_stone = np.array([46.0, 42.0, 72.0], dtype=np.float32)
    stone_col = np.where(is_red[..., None], stained_stone, normal_stone)
    warped = warped * (1.0 - rock_w) + stone_col * rock_w
    del slope_mag, scree_w, cliff_w, peak_w, rock_w

    river_dist = cv2.distanceTransform((hydro != 1).astype(np.uint8), cv2.DIST_L2, 5)
    riparian_w = np.clip(1.0 - (river_dist / (5.0 * scale_f)), 0.0, 0.42) * land * (~is_red)
    riparian_col = np.array([58.0, 92.0, 64.0], dtype=np.float32)
    warped = warped * (1.0 - riparian_w[..., None]) + riparian_col * riparian_w[..., None]

    return np.clip(warped, 0, 255).astype(np.uint8)

def apply_clipped_disco_golden_hour(shaded_u8, elev):
    h, w, _ = shaded_u8.shape
    scale_f = w / 2048.0
    radius = max(4, int(round(BASE_BRUSH_RADIUS * scale_f)))
    land_mask = elev >= 0

    _, nearest_land_idx = distance_transform_edt(~land_mask, return_indices=True)
    land_extrap = shaded_u8[nearest_land_idx[0], nearest_land_idx[1]]
    del nearest_land_idx

    _, nearest_sea_idx = distance_transform_edt(land_mask, return_indices=True)
    sea_extrap = shaded_u8[nearest_sea_idx[0], nearest_sea_idx[1]]
    del nearest_sea_idx
    gc.collect()

    land_paint = land_extrap
    sea_paint = sea_extrap
    for _ in range(PAINTERLY_PASSES):
        land_paint = kuwahara_filter(land_paint, radius=radius)
        sea_paint = kuwahara_filter(sea_paint, radius=radius)

    p_float = np.where(land_mask[..., None], land_paint.astype(np.float32), sea_paint.astype(np.float32))
    del land_paint, sea_paint
    gc.collect()

    p_float = np.clip((p_float - 112.0) * 1.12 + 118.0, 0, 255)

    elev_scale = w / 3035.0
    dy, dx = np.gradient(gaussian_filter(elev, sigma=1.3 * elev_scale))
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

def main():
    t0 = time.time()
    print(f"Rendering clean fog-free base map ({RENDER_WIDTH}px)...")

    with rasterio.open(ELEVATION_TIF) as src:
        orig_h, orig_w = src.height, src.width
        w = min(RENDER_WIDTH, orig_w)
        h = int(round(orig_h * (w / orig_w)))
        elev = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear).astype(np.float32)

    with rasterio.open(HYDRO_TIF) as src:
        hydro = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)

    biomes = cv2.imread(BIOMES_PNG, cv2.IMREAD_COLOR)
    if biomes is None:
        raise FileNotFoundError(f"Could not find '{BIOMES_PNG}'.")
    if biomes.shape[:2] != (h, w):
        biomes = cv2.resize(biomes, (w, h), interpolation=cv2.INTER_NEAREST)

    scale_f = w / 3035.0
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
    dy, dx = np.gradient(micro_dem)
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
    del base_rgb
    gc.collect()

    final_base = apply_clipped_disco_golden_hour(shaded_u8, elev)
    del shaded_u8
    gc.collect()

    # Pure cerulean-teal deep water currents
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
        brush_r = max(4, int(round(BASE_BRUSH_RADIUS * (w / 2048.0))))
        sea_painted = kuwahara_filter(sea_u8, radius=brush_r)
        sea_glazed = cv2.addWeighted(final_base, 0.45, sea_painted, 0.55, 0)
        final_base = np.where(ocean[..., None], sea_glazed, final_base)

    cv2.imwrite(OUTPUT_CLEAN_BASE, final_base)
    print(f"Done in {time.time() - t0:.1f}s! Saved {OUTPUT_CLEAN_BASE}")

if __name__ == "__main__":
    main()
