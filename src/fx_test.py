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
# CONFIGURATION (PREVIEW ONLY - FAST)
# ==========================================
ELEVATION_TIF = "elevation_5ft.tif"
HYDRO_TIF = "hydro_mask.tif"
BIOMES_PNG = "biomes.png"
OUTPUT_PREVIEW = "world_rendered_base.png"

PREVIEW_WIDTH = 4096
WARP_STRENGTH_PX = 24.0

# Painterly & Golden-Hour Tuning
BASE_BRUSH_RADIUS = 5
PAINTERLY_PASSES = 2
GOLDEN_WARMTH = 1.35
SUN_AZIMUTH_DEG = 250.0
SUN_ALTITUDE_DEG = 20.0
INK_LINE_STRENGTH = 0.38

# Geothermal Bokeh/Bloom & Painterly Mist
GEOTHERMAL_BOKEH_STRENGTH = 1.25   # Glowing underwater fire-core bokeh & bloom in deep trenches
MIST_STRENGTH = 0.45               # Oil-painted coastal sea-fog intensity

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

    # 1. Subtle bloodstained red (desaturated to 0.44 so it reads as an ancient stain on dark rock)
    sat_mult = np.where(is_red, 0.1, 0.52)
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
    stained_stone = np.array([46.0, 42.0, 72.0], dtype=np.float32)  # Subtly stained dark ironstone BGR
    stone_col = np.where(is_red[..., None], stained_stone, normal_stone)
    warped = warped * (1.0 - rock_w) + stone_col * rock_w
    del slope_mag, scree_w, cliff_w, peak_w, rock_w

    river_dist = cv2.distanceTransform((hydro != 1).astype(np.uint8), cv2.DIST_L2, 5)
    riparian_w = np.clip(1.0 - (river_dist / (5.0 * scale_f)), 0.0, 0.42) * land * (~is_red)
    riparian_col = np.array([58.0, 92.0, 64.0], dtype=np.float32)
    warped = warped * (1.0 - riparian_w[..., None]) + riparian_col * riparian_w[..., None]

    return np.clip(warped, 0, 255).astype(np.uint8)

def apply_clipped_disco_golden_hour(shaded_u8, elev):
    """
    2. Runs Kuwahara brushstrokes on LAND and SEA independently so brushstrokes
    clip 100% cleanly inside the inked island shorelines without bleeding across coasts.
    """
    h, w, _ = shaded_u8.shape
    scale_f = w / 2048.0
    radius = max(4, int(round(BASE_BRUSH_RADIUS * scale_f)))
    land_mask = elev >= 0

    # Extrapolate land colors outward into ocean before filtering so coastal brush windows never sample blue sea
    _, nearest_land_idx = distance_transform_edt(~land_mask, return_indices=True)
    land_extrap = shaded_u8[nearest_land_idx[0], nearest_land_idx[1]]
    del nearest_land_idx

    # Extrapolate sea colors inward under islands so sea brush windows never sample brown land
    _, nearest_sea_idx = distance_transform_edt(land_mask, return_indices=True)
    sea_extrap = shaded_u8[nearest_sea_idx[0], nearest_sea_idx[1]]
    del nearest_sea_idx
    gc.collect()

    print(f"Painting clipped land & sea brushstrokes ({PAINTERLY_PASSES} passes, radius={radius}px)...")
    land_paint = land_extrap
    sea_paint = sea_extrap
    for _ in range(PAINTERLY_PASSES):
        land_paint = kuwahara_filter(land_paint, radius=radius)
        sea_paint = kuwahara_filter(sea_paint, radius=radius)

    # Composite with crisp coastline clip
    p_float = np.where(land_mask[..., None], land_paint.astype(np.float32), sea_paint.astype(np.float32))
    del land_paint, sea_paint
    gc.collect()

    # Balanced S-curve contrast
    p_float = np.clip((p_float - 112.0) * 1.12 + 118.0, 0, 255)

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

    # Crisp Hand-Inked Coastline & Ridge Etching (now aligns 1:1 with clipped brushstrokes)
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

def apply_geothermal_bokeh_and_bloom(base_bgr, elev, scale_f):
    """Adds subtle luminous turquoise-teal thermal currents in deep water (keeps pure blue-teal harmony)."""
    h, w, _ = base_bgr.shape
    ocean = elev < 0
    if not np.any(ocean) or GEOTHERMAL_BOKEH_STRENGTH <= 0:
        return base_bgr

    deep_zone = np.clip((-elev - 2600.0) / 5500.0, 0.0, 1.0) ** 1.2
    plumes = generate_noise((h, w), [(85 * scale_f, 0.6), (32 * scale_f, 0.4)], seed=777)
    current = deep_zone * np.clip((plumes + 0.25) * 0.85, 0.0, 1.0)
    del deep_zone, plumes

    current /= (float(np.percentile(current[ocean], 99.0)) + 1e-6)
    current = np.clip(current, 0.0, 1.0) * GEOTHERMAL_BOKEH_STRENGTH

    fb = base_bgr.astype(np.float32)
    # Pure marine cerulean-teal lift (no orange/brown mud)
    fb[ocean, 0] += current[ocean] * 22.0
    fb[ocean, 1] += current[ocean] * 34.0
    fb[ocean, 2] += current[ocean] * 8.0

    sea_u8 = np.clip(fb, 0, 255).astype(np.uint8)
    del fb, current

    brush_r = max(4, int(round(BASE_BRUSH_RADIUS * (w / 2048.0))))
    sea_painted = kuwahara_filter(sea_u8, radius=brush_r)
    del sea_u8

    sea_glazed = cv2.addWeighted(base_bgr, 0.45, sea_painted, 0.55, 0)
    return np.where(ocean[..., None], sea_glazed, base_bgr)

def composite_painterly_mist(base_bgr, elev, scale_f):
    """
    5. Generates coastal sea-fog and runs a Kuwahara brushstroke pass on it
    so the mist matches the oil-painted style of the terrain.
    """
    h, w = elev.shape
    land_u8 = (elev >= 0).astype(np.uint8)
    dist_offshore = cv2.distanceTransform(1 - land_u8, cv2.DIST_L2, 5)
    dist_inland = cv2.distanceTransform(land_u8, cv2.DIST_L2, 5)

    coast_band = np.exp(-((dist_offshore / (48.0 * scale_f)) ** 2)) * np.exp(-((dist_inland / (20.0 * scale_f)) ** 2))
    del dist_offshore, dist_inland

    fog_noise = generate_noise((h, w), [(45 * scale_f, 0.55), (18 * scale_f, 0.30), (6 * scale_f, 0.15)], seed=303)
    fog_patches = np.clip((fog_noise + 0.32) * 1.15, 0.0, 1.0)
    del fog_noise

    alpha_raw = np.clip(coast_band * fog_patches * 255.0 * MIST_STRENGTH, 0, 220).astype(np.uint8)
    del coast_band, fog_patches

    # Convert mist alpha to 3-channel and apply Kuwahara brushstrokes so fog forms faceted oil daubs
    mist_rgb_in = np.stack([alpha_raw] * 3, axis=-1)
    brush_r = max(3, int(round(4 * (w / 2048.0))))
    mist_painted = kuwahara_filter(mist_rgb_in, radius=brush_r).astype(np.float32) / 255.0
    del alpha_raw, mist_rgb_in

    alpha = np.clip(mist_painted * 0.62, 0.0, 0.62)
    mist_col = np.array([225.0, 232.0, 242.0], dtype=np.float32)  # Warm golden-pearl oil-painted fog (BGR)

    comp = base_bgr.astype(np.float32) * (1.0 - alpha) + mist_col * alpha
    return np.clip(comp, 0, 255).astype(np.uint8)

def main():
    t0 = time.time()
    print("Loading elevation, hydrology, and biome layers at 4K preview resolution...")

    with rasterio.open(ELEVATION_TIF) as src:
        orig_h, orig_w = src.height, src.width
        w = min(PREVIEW_WIDTH, orig_w)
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
    print("Applying organic noise-warped biome transitions...")
    base_rgb = warp_and_texture_biomes(biomes, elev, hydro).astype(np.float32)
    del biomes
    gc.collect()

    # Colorize Ocean: Rich marine cerulean & natural teal shelves (no neon cyan rim)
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

    final_base = apply_clipped_disco_golden_hour(shaded_u8, elev)
    del shaded_u8
    gc.collect()

    print("Adding geothermal underwater bokeh & bloom...")
    final_base = apply_geothermal_bokeh_and_bloom(final_base, elev, scale_f)

    print("Compositing oil-painted coastal mist...")
    final_preview = composite_painterly_mist(final_base, elev, scale_f)

    cv2.imwrite(OUTPUT_PREVIEW, final_preview)
    print(f"Done in {time.time() - t0:.1f}s! Check {OUTPUT_PREVIEW}.")

if __name__ == "__main__":
    main()
