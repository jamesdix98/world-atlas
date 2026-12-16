import os
import math
import numpy as np
from PIL import Image, ImageFilter

def bake_24h_continent_shadows(
    heightmap_path="elevation_5ft.tif",
    output_dir="assets/shadows_24h",
    num_hours=24,
    max_ray_steps=48,
    height_scale=35.0
):
    os.makedirs(output_dir, exist_ok=True)
    
    # Load grayscale heightmap (0 = ocean, 255 = highest peaks)
    hm_img = Image.open(heightmap_path).convert("L")
    w, h = hm_img.size
    hm = np.asarray(hm_img, dtype=np.float32) / 255.0
    ocean_mask = hm <= 0.02

    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)

    for hour in range(num_hours):
        # Continuous 24-hour cycle (0.0 to 1.0, noon at 0.5)
        t = hour / float(num_hours)
        
        # Azimuth: East (morning) -> South/Central (noon) -> West (evening) -> North/Wrap (night)
        # Full 360-degree rotation over 24 hours
        azimuth_rad = (t - 0.25) * 2.0 * math.pi
        
        # Elevation angle: more central overhead arc (18 deg at midnight -> 68 deg at noon)
        # Prevents overly long diagonal streaks while keeping 3D relief all 24 hours
        sun_arc = 0.5 - 0.5 * math.cos(t * 2.0 * math.pi)  # 0 at 00:00, 1 at 12:00
        elevation_deg = 18.0 + (50.0 * sun_arc)
        tan_elev = math.tan(math.radians(elevation_deg))

        # Direction vector toward the sun (wraps horizontally across cylindrical world)
        dx = math.cos(azimuth_rad)
        dy = math.sin(azimuth_rad) * 0.45  # Dampened Y-tilt keeps shadows more central

        shadow_accum = np.zeros((h, w), dtype=np.float32)

        for step in range(1, max_ray_steps + 1):
            sample_x = (x_grid + dx * step) % w
            sample_y = np.clip(y_grid + dy * step, 0, h - 1)

            ix = sample_x.astype(np.int32)
            iy = sample_y.astype(np.int32)

            sample_h = hm[iy, ix]
            # Required height to cast a shadow at this distance & central elevation
            ray_h = hm + (step * tan_elev) / height_scale
            occluded = np.clip((sample_h - ray_h) * 6.0, 0.0, 1.0)
            shadow_accum = np.maximum(shadow_accum, occluded)

        # Zero out shadows over deep ocean if you only want terrain/coastline cast shadows
        # (Comment out next line if you want mountains to cast shadows onto adjacent water)
        # shadow_accum[ocean_mask] *= 0.35

        # Soften shadow edges
        shadow_img = Image.fromarray((shadow_accum * 255).astype(np.uint8), mode="L")
        shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(radius=2.2))
        shadow_smooth = np.asarray(shadow_img, dtype=np.float32) / 255.0

        # Build RGBA frame: dark warm-indigo shadow on transparent background
        # Night hours (00:00-04:00, 21:00-23:00) stay subtle (0.38) so terrain remains readable
        night_weight = 0.38 + 0.32 * sun_arc
        alpha = (shadow_smooth * night_weight * 255.0).astype(np.uint8)

        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = 28   # Warm charcoal-indigo shadow R
        rgba[..., 1] = 24   # G
        rgba[..., 2] = 36   # B
        rgba[..., 3] = alpha

        out_file = os.path.join(output_dir, f"shadow_{hour:02d}.png")
        Image.fromarray(rgba, mode="RGBA").save(out_file)
        print(f"Baked {out_file} (Elevation: {elevation_deg:.1f}°)")

if __name__ == "__main__":
    bake_24h_continent_shadows()

