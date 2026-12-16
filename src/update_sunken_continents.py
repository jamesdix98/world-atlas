import rasterio
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter

with rasterio.open("elevation_5ft.tif") as src:
    elev = src.read(1).astype(np.float32)
    profile = src.profile.copy()

h, w = elev.shape
scale_f = w / 3035.0
land = elev >= 0
ocean = ~land

# 1. Connected sunken continental shelves radiating from real 0ft islands
dist_from_land = cv2.distanceTransform(ocean.astype(np.uint8), cv2.DIST_L2, 5)
shelf_apron = np.exp(-((dist_from_land / (220.0 * scale_f)) ** 1.6))

rng = np.random.default_rng(202)
n1 = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma=90 * scale_f, mode="wrap")
n2 = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma=32 * scale_f, mode="wrap")
n1 /= (np.std(n1) + 1e-6)
n2 /= (np.std(n2) + 1e-6)
tectonic = np.clip(0.55 + (n1 * 0.30 + n2 * 0.15), 0.15, 1.0)

sunken_lift = shelf_apron * tectonic * 2600.0
elev[ocean] = np.minimum(-35.0, elev[ocean] + sunken_lift[ocean])

# 2. Fill the deep void between the 4 top-right islands into a drowned steppe plateau
yy, xx = np.meshgrid(np.arange(h, dtype=np.float32) / h, np.arange(w, dtype=np.float32) / w, indexing="ij")
# Smooth elliptical basin centered between the 4 northeastern islands (x ~ 0.78, y ~ 0.28)
ne_steppe = np.exp(-(((xx - 0.78) / 0.17) ** 2 + ((yy - 0.28) / 0.16) ** 2))
steppe_mask = ocean & (ne_steppe > 0.05)

# Gently raise the floor of that basin toward -1,450ft (modulated by tectonic noise so it feels natural)
target_steppe_elev = -1450.0 + (n2 * 380.0)
blend_w = np.clip(ne_steppe * 1.15, 0.0, 0.92)
elev[steppe_mask] = np.maximum(
    elev[steppe_mask],
    elev[steppe_mask] * (1.0 - blend_w[steppe_mask]) + target_steppe_elev[steppe_mask] * blend_w[steppe_mask]
)
elev[ocean] = np.minimum(-35.0, elev[ocean])

elev_int16 = (np.round(elev / 5.0) * 5.0).astype(np.int16)
with rasterio.open("elevation_5ft.tif", "w", **profile) as dst:
    dst.write(elev_int16, 1)

print("Updated elevation_5ft.tif with sunken continents and filled northeastern drowned steppe!")
