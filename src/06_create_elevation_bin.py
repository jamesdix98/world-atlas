import json
import numpy as np
import rasterio
from rasterio.enums import Resampling

ELEVATION_TIF = "elevation_5ft.tif"
OUT_BIN = "elevation_grid.bin"
OUT_META = "elevation_meta.json"
GRID_WIDTH = 2048

with rasterio.open(ELEVATION_TIF) as src:
    orig_h, orig_w = src.height, src.width
    w = min(GRID_WIDTH, orig_w)
    h = int(round(orig_h * (w / orig_w)))
    elev = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear)

# Quantize to exact 5ft increments as Int16 (-32,768ft to +32,767ft)
elev_5ft = (np.round(elev / 5.0) * 5.0).astype(np.int16)
elev_5ft.tofile(OUT_BIN)

max_dim = float(max(w, h))
norm_w = w / max_dim
norm_h = h / max_dim
x_off = (1.0 - norm_w) * 0.5
y_off = (1.0 - norm_h) * 0.5

with open(OUT_META, "w") as f:
    json.dump({
        "cols": w,
        "rows": h,
        "x_off": round(x_off, 6),
        "y_off": round(y_off, 6),
        "norm_w": round(norm_w, 6),
        "norm_h": round(norm_h, 6),
        "step_ft": 5
    }, f, indent=2)

print(f"Exported {OUT_BIN} ({w}x{h} Int16 = {elev_5ft.nbytes / 1e6:.2f} MB) + {OUT_META}!")
