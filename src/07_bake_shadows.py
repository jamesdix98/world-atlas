# Required libraries:
# pip install opencv-python-headless numpy scipy rasterio

import os
import gc
import math
import cv2
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter

ELEVATION_TIF = "elevation_5ft.tif"
TILES_SHADOW_DIR = "tiles/shadows"
TILE_SIZE = 256
SHADOW_MAX_ZOOM = 5        # Zoom 5 = 8192x8192 (fast, lightweight, identical soft-shadow quality)

def compute_raymarched_shadow(elev, azimuth_deg, sun_altitude_deg, max_dist_px=280):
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
    print("Loading elevation_5ft.tif...")
    with rasterio.open(ELEVATION_TIF) as src:
        elev = src.read(1).astype(np.float32)

    h, w = elev.shape

    for hour in range(5, 21):
        day_t = (hour - 5.0) / 15.0  # 0.0 at 05:00 -> 1.0 at 20:00
        az = round(78.0 + day_t * 204.0, 1)
        alt = round(7.0 + math.sin(day_t * math.pi) * 61.0, 1)
        hour_str = f"{hour:02d}"

        print(f"Baking {hour_str}:00 shadows (azimuth={az}°, altitude={alt}°)...")
        sh = compute_raymarched_shadow(elev, az, alt)
        sh_bgra = np.zeros((h, w, 4), dtype=np.uint8)
        sh_bgra[..., 0] = 28   # Twilight violet-indigo shadow tint (B)
        sh_bgra[..., 1] = 12   # (G)
        sh_bgra[..., 2] = 14   # (R)
        sh_bgra[..., 3] = np.clip(sh * 195.0, 0, 195).astype(np.uint8)
        slice_xyz_tiles(sh_bgra, os.path.join(TILES_SHADOW_DIR, hour_str), SHADOW_MAX_ZOOM, TILE_SIZE)
        del sh, sh_bgra
        gc.collect()

    print("Done! All 16 hourly solar shadow layers (05:00 - 20:00) baked.")

if __name__ == "__main__":
    main()
