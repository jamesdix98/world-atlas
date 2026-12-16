import rasterio
import numpy as np
import cv2

with rasterio.open("elevation_5ft.tif") as src:
    elev = src.read(1).astype(np.float32)

with rasterio.open("hydro_mask.tif") as src:
    hydro = src.read(1)

h, w = elev.shape
land = elev >= 0

# 1. Compute subtle grayscale hillshade so mountain ridges and valleys stand out clearly
dy, dx = np.gradient(elev)
slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * 0.14)
aspect = np.arctan2(-dx, dy)
shade = np.sin(np.pi / 4) * np.sin(slope) + np.cos(np.pi / 4) * np.cos(slope) * np.cos(
    (315 * np.pi / 180) - aspect
)
shade = np.clip((shade + 1.0) * 0.5, 0.35, 1.05)

# 2. Build high-contrast light guide canvas
guide = np.full((h, w, 3), (225, 215, 200), dtype=np.float32)  # Muted ocean background (BGR)

# Subtle elevation brightness + hillshade on land (brighter peaks, darker valleys)
max_h = max(1.0, float(elev[land].max())) if np.any(land) else 1.0
t_land = np.clip(elev / max_h, 0.0, 1.0)
land_val = (185.0 + t_land * 65.0) * shade
guide[land] = np.stack([land_val[land]] * 3, axis=-1)

guide = np.clip(guide, 0, 255).astype(np.uint8)

# 3. Draw 500ft major elevation contour lines so mountain heights are easy to judge
for z in range(500, int(max_h) + 500, 500):
    z_mask = (elev >= z).astype(np.uint8)
    z_cnts, _ = cv2.findContours(z_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(guide, z_cnts, -1, (110, 105, 100), 1)

# 4. Overlay rivers (blue) and crisp 0ft coastline (dark charcoal)
guide[hydro == 1] = (215, 145, 55)
coast_cnts, _ = cv2.findContours(land.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(guide, coast_cnts, -1, (30, 30, 30), 2)

cv2.imwrite("biome_paint_guide.png", guide)
print("Saved biome_paint_guide.png with shaded mountain ranges and 500ft contours!")
