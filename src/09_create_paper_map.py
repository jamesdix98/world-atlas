# Required libraries:
# pip install opencv-python-headless numpy scipy rasterio

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter

ELEVATION_TIF = "elevation_5ft.tif"
HYDRO_TIF = "hydro_mask.tif"
OUT_PAPER_PNG = "world_paper_map.png"
OUT_WIDTH = 4096

def main():
    print("Rendering aged parchment cartographic map...")
    with rasterio.open(ELEVATION_TIF) as src:
        orig_h, orig_w = src.height, src.width
        w = min(OUT_WIDTH, orig_w)
        h = int(round(orig_h * (w / orig_w)))
        elev = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear).astype(np.float32)

    with rasterio.open(HYDRO_TIF) as src:
        hydro = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)

    scale_f = w / 3035.0
    land = elev >= 0

    # 1. Warm aged parchment grain texture (BGR)
    rng = np.random.default_rng(1492)
    grain1 = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma=28 * scale_f, mode="wrap")
    grain2 = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma=3.5 * scale_f, mode="wrap")
    grain = (grain1 / (np.std(grain1) + 1e-6)) * 8.0 + (grain2 / (np.std(grain2) + 1e-6)) * 4.5

    paper = np.zeros((h, w, 3), dtype=np.float32)
    paper[..., 0] = np.where(land, 168.0, 178.0) + grain
    paper[..., 1] = np.where(land, 206.0, 210.0) + grain
    paper[..., 2] = np.where(land, 234.0, 232.0) + grain

    # 2. Concentric coastal ink ripple lines offshore
    dist_offshore = cv2.distanceTransform((~land).astype(np.uint8), cv2.DIST_L2, 5)
    for ring_dist, alpha in [(7 * scale_f, 0.28), (16 * scale_f, 0.18), (28 * scale_f, 0.10)]:
        ring_mask = np.exp(-(((dist_offshore - ring_dist) / (1.2 * scale_f)) ** 2)) * (~land)
        paper *= (1.0 - (ring_mask * alpha)[..., None])

    # 3. Sepia ink hillshading & ridge hachures on mountains
    dy, dx = np.gradient(gaussian_filter(elev, sigma=1.4 * scale_f))
    slope_mag = np.hypot(dx, dy) * scale_f
    aspect = np.arctan2(-dx, dy)
    slope_ang = np.pi / 2.0 - np.arctan(slope_mag * 0.14)
    shade = np.sin(np.pi / 4) * np.sin(slope_ang) + np.cos(np.pi / 4) * np.cos(slope_ang) * np.cos((315 * np.pi / 180) - aspect)

    ink_shade = np.clip(-shade, 0.0, 1.0) * land * np.clip(slope_mag / 18.0, 0.0, 0.65)
    paper *= (1.0 - (ink_shade * 0.55)[..., None])

    # 4. Cartographic latitude/longitude graticule lines
    grid_step = int(round(256 * scale_f))
    for gx_pos in range(0, w, grid_step):
        paper[:, max(0, gx_pos - 1) : gx_pos + 1] *= 0.90
    for gy_pos in range(0, h, grid_step):
        paper[max(0, gy_pos - 1) : gy_pos + 1, :] *= 0.90

    out = np.clip(paper, 0, 255).astype(np.uint8)

    # 5. Crisp sepia-ink coastlines & rivers
    sepia_ink = (42, 58, 86)  # Deep iron-gall sepia BGR
    out[hydro == 1] = (72, 92, 118)
    coast_cnts, _ = cv2.findContours(land.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, coast_cnts, -1, sepia_ink, max(1, int(round(1.6 * scale_f))), lineType=cv2.LINE_AA)

    # Subtle vignette border
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    vignette = np.clip(1.0 - (np.maximum(np.abs(xx), np.abs(yy)) ** 6) * 0.25, 0.72, 1.0)
    out = np.clip(out.astype(np.float32) * vignette[..., None], 0, 255).astype(np.uint8)

    cv2.imwrite(OUT_PAPER_PNG, out)
    print(f"Done! Saved {OUT_PAPER_PNG} ({w}x{h}).")

if __name__ == "__main__":
    main()
