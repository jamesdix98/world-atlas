import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter

with rasterio.open("elevation_5ft.tif") as src:
    orig_h, orig_w = src.height, src.width
    w = min(4096, orig_w)
    h = int(round(orig_h * (w / orig_w)))
    elev = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear).astype(np.float32)

scale_f = w / 3035.0
smooth_z = gaussian_filter(elev, sigma=1.6)
dy, dx = np.gradient(smooth_z)

slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * (0.14 / scale_f))
aspect = np.arctan2(-dx, dy)

sun_alt = np.deg2rad(22.0)
sun_az = np.deg2rad(250.0)
shade = np.sin(sun_alt) * np.sin(slope) + np.cos(sun_alt) * np.cos(slope) * np.cos(sun_az - aspect)

# White (255) = invisible under MULTIPLY; shaded slopes darken smoothly down to 115
gray = np.clip(235.0 + shade * 65.0, 115, 255).astype(np.uint8)
gray[elev < 0] = 255  # Pure white over ocean so sea textures stay 100% untouched

cv2.imwrite("world_hillshade_gray.png", gray)
print("Saved MULTIPLY-ready world_hillshade_gray.png!")
