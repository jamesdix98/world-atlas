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
SHADOW_MAX_ZOOM = 5

# Configurable planetary lighting
SHADOW_HEIGHT_SCALE = 0.1
SHADOW_STRENGTH = 230.0

def compute_raymarched_shadow(elev, hour, max_dist_px=320):
    h, w = elev.shape

    work_w = min(4096, w)
    scale_f = work_w / w
    work_h = max(1, int(round(h * scale_f)))

    elev_small = cv2.resize(
        elev,
        (work_w, work_h),
        interpolation=cv2.INTER_AREA
    )

    z_scaled = np.maximum(
        elev_small, 0.0
    ) * (SHADOW_HEIGHT_SCALE * scale_f)

    yy, xx = np.meshgrid(
        np.arange(work_h, dtype=np.float32),
        np.arange(work_w, dtype=np.float32),
        indexing="ij"
    )
    
    # Sun longitude matches JavaScript.
    sun_x = (1.0 - hour / 24.0) % 1.0

    # Normalized geographical coordinates.
    longitude = (xx + 0.5) / work_w
    latitude = np.radians(
        90.0 - ((yy + 0.5) / work_h) * 180.0
    )

    # Sun positioned slightly south of the equator.
    declination = math.radians(5.0)

    hour_angle = (
        (longitude - sun_x + 0.5) % 1.0 - 0.5
    ) * 2.0 * np.pi

    # Solar direction in local east/north/up coordinates.
    sun_east = (
        -math.cos(declination) *
        np.sin(hour_angle)
    )

    sun_north = (
        math.sin(declination) * np.cos(latitude)
        - math.cos(declination) *
        np.sin(latitude) * np.cos(hour_angle)
    )

    sun_up = (
        np.sin(latitude) * math.sin(declination)
        + np.cos(latitude) * math.cos(declination) *
        np.cos(hour_angle)
    )

    # Solar altitude above the local horizon.
    altitude = np.arcsin(
        np.clip(sun_up, -1.0, 1.0)
    )

    daylight = sun_up

    tan_alt = np.tan(
        np.maximum(altitude, math.radians(3.0))
    )

    # Convert solar direction to image coordinates.
    dir_x = sun_east
    dir_y = -sun_north

    magnitude = np.maximum(
        np.hypot(dir_x, dir_y), 0.0001
    )

    step_x = dir_x / magnitude
    step_y = dir_y / magnitude

    shadow = np.zeros(
        (work_h, work_w),
        dtype=np.float32
    )

    scaled_dist = int(
        round(max_dist_px * scale_f)
    )

    for d in range(2, scaled_dist, 3):

        sx = np.floor(
            xx + step_x * d
        ).astype(np.int32) % work_w

        sy = np.clip(
            np.floor(yy + step_y * d),
            0,
            work_h - 1
        ).astype(np.int32)

        blocker_h = (
            z_scaled[sy, sx] - d * tan_alt
        )

        drop = np.clip(
            (blocker_h - z_scaled) /
            (95.0 * scale_f),
            0.0,
            1.0
        )

        shadow = np.maximum(shadow, drop)

    # Fade terrain shadows near the terminator.
    # JavaScript handles planetary night darkness.
    daylight_fade = np.clip(
        daylight / 0.20, 0.0, 1.0
    )

    shadow *= daylight_fade

    # Smooth the polar edges.
    border = min(
        work_h // 2,
        max(1, int(28 * scale_f))
    )

    # Preserve terrain shadows near the polar edges.
    border = min(
        work_h // 2,
        max(1, int(4 * scale_f))
    )

    if border > 0:
        shadow[:border, :] *= np.linspace(
            0.85, 1.0, border
        )[:, None]

        shadow[-border:, :] *= np.linspace(
            1.0, 0.85, border
        )[:, None]

    shadow = gaussian_filter(
        shadow,
        sigma=1.2,
        mode=("nearest", "wrap")
    )

    return cv2.resize(
        shadow,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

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
    with rasterio.open(ELEVATION_TIF) as src:
        elev = src.read(1).astype(np.float32)

    h, w = elev.shape

    for hour in range(24):

        hour_str = f"{hour:02d}"

        print(
            f"Baking planetary shadows "
            f"for {hour_str}:00..."
        )

        sh = compute_raymarched_shadow(
            elev, hour
        )

        sh_bgra = np.zeros(
            (h, w, 4),
            dtype=np.uint8
        )

        # Deep painterly indigo shadows (BGRA)
        sh_bgra[..., 0] = 58
        sh_bgra[..., 1] = 32
        sh_bgra[..., 2] = 36

        sh_bgra[..., 3] = np.clip(
            sh * SHADOW_STRENGTH,
            0,
            SHADOW_STRENGTH
        ).astype(np.uint8)

        slice_xyz_tiles(
            sh_bgra,
            os.path.join(
                TILES_SHADOW_DIR,
                hour_str
            ),
            SHADOW_MAX_ZOOM,
            TILE_SIZE
        )

        del sh, sh_bgra
        gc.collect()

    print(
        "Done! Baked all 24 planetary "
        "shadow layers."
    )


if __name__ == "__main__":
    main()