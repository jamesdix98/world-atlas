# Required libraries:
# pip install opencv-python-headless numpy scipy rasterio

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter

ELEVATION_TIF = "elevation_5ft.tif"
OUT_NORMAL_PNG = "world_normal_map.png"
OUT_WIDTH = 4096

def main():
    print("Generating tangent-space normal map...")
    with rasterio.open(ELEVATION_TIF) as src:
        orig_h, orig_w = src.height, src.width
        w = min(OUT_WIDTH, orig_w)
        h = int(round(orig_h * (w / orig_w)))
        elev = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear).astype(np.float32)

    scale_f = w / 3035.0
    smooth_z = gaussian_filter(elev, sigma=1.2)
    dy, dx = np.gradient(smooth_z)

    strength = 0.085 / scale_f
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(nx)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= norm
    ny /= norm
    nz /= norm

    # Pack [-1..1] normals into [0..255] BGR image (R=X, G=Y, B=Z)
    normal_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    normal_bgr[..., 2] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    normal_bgr[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    normal_bgr[..., 0] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    cv2.imwrite(OUT_NORMAL_PNG, normal_bgr)
    print(f"Done! Saved {OUT_NORMAL_PNG} ({w}x{h}).")

if __name__ == "__main__":
    main()
