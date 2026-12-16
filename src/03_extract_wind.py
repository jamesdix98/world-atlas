# Required libraries:
# pip install pypdfium2 opencv-python-headless numpy scipy rasterio

import os
import gc
import json
import pypdfium2 as pdfium
import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter, distance_transform_edt

# ==========================================
# CONFIGURATION
# ==========================================
WIND_PDF = "Winds.pdf"                     # Change to "wind.pdf" if named differently
ELEVATION_TIF = "elevation_5ft.tif"
CROP_JSON = "master_crop.json"

OUTPUT_WIND_JSON = "wind_field.json"
OUTPUT_PREVIEW = "preview_wind.png"

WORK_WIDTH = 2560                          # Low-RAM working resolution (3.3x finer than output grid)
GRID_COLS = 768                            # Dense 768x542 vector grid for Foundry VTT
PREVIEW_WIDTH = 4096                       # Crisp 4K preview image
WIND_DARKNESS_THRESHOLD = 252
USE_PLANETARY_BANDS = True
VORTEX_COUNTER_CLOCKWISE = True
VORTEX_INWARD_PULL = 0.28
COASTAL_HUG_STRENGTH = 0.45

def extract_hand_drawn_wind(pdf_path, crop_cfg, elev_hi):
    work_h, work_w = elev_hi.shape
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Could not find '{pdf_path}'. Check the exact filename in your folder.")

    # Render PDF directly at proportional scale for WORK_WIDTH (avoids 8K RAM spike)
    ratio = work_w / float(crop_cfg["x_max"] - crop_cfg["x_min"])
    render_w = int(round(crop_cfg["target_width"] * ratio))

    pdf = pdfium.PdfDocument(pdf_path)
    page = pdf[0]
    width_pts, _ = page.get_size()
    bitmap = page.render(scale=(render_w / width_pts))
    img = np.array(bitmap.to_pil().convert("L"), dtype=np.uint8)
    pdf.close()

    y0 = int(round(crop_cfg["y_min"] * ratio))
    y1 = y0 + work_h
    x0 = int(round(crop_cfg["x_min"] * ratio))
    x1 = x0 + work_w
    cropped = img[y0:y1, x0:x1]
    del img
    gc.collect()

    if cropped.shape != (work_h, work_w):
        cropped = cv2.resize(cropped, (work_w, work_h), interpolation=cv2.INTER_AREA)

    raw_strokes = (cropped < WIND_DARKNESS_THRESHOLD).astype(np.uint8)
    print(f"Detected {int(np.sum(raw_strokes)):,} wind pixels from {pdf_path}.")
    del cropped

    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    strokes = cv2.dilate(raw_strokes, k_dilate, iterations=1)
    del raw_strokes

    # Auto-detect vortex center in lower-central sea
    density = gaussian_filter(strokes.astype(np.float32), sigma=work_w * 0.04)
    vy0, vy1 = int(work_h * 0.55), int(work_h * 0.88)
    vx0, vx1 = int(work_w * 0.30), int(work_w * 0.70)
    peak_y, peak_x = np.unravel_index(np.argmax(density[vy0:vy1, vx0:vx1]), (vy1 - vy0, vx1 - vx0))
    vortex_cy = float(vy0 + peak_y)
    vortex_cx = float(vx0 + peak_x)
    del density

    # Local tangent orientation
    blur_s = gaussian_filter(strokes.astype(np.float32), sigma=2.5)
    gy, gx = np.gradient(blur_s)
    del blur_s
    angle = np.arctan2(gx, -gy)
    del gy, gx
    cos2 = (np.cos(2.0 * angle) * strokes).astype(np.float32)
    sin2 = (np.sin(2.0 * angle) * strokes).astype(np.float32)
    del angle

    strokes_cyl = np.hstack([strokes, strokes, strokes])
    del strokes
    _, nearest_idx = distance_transform_edt(strokes_cyl == 0, return_indices=True)
    del strokes_cyl
    gc.collect()

    cos2_cyl = np.hstack([cos2, cos2, cos2])
    cos2_filled = gaussian_filter(cos2_cyl[nearest_idx[0], nearest_idx[1]], sigma=4.5)[:, work_w : 2 * work_w]
    del cos2, cos2_cyl

    sin2_cyl = np.hstack([sin2, sin2, sin2])
    sin2_filled = gaussian_filter(sin2_cyl[nearest_idx[0], nearest_idx[1]], sigma=4.5)[:, work_w : 2 * work_w]
    del sin2, sin2_cyl, nearest_idx
    gc.collect()

    smooth_angle = 0.5 * np.arctan2(sin2_filled, cos2_filled)
    del sin2_filled, cos2_filled
    vx = np.cos(smooth_angle)
    vy = np.sin(smooth_angle)
    del smooth_angle

    yy, xx = np.meshgrid(np.arange(work_h, dtype=np.float32), np.arange(work_w, dtype=np.float32), indexing="ij")
    dx_v = xx - vortex_cx
    dy_v = yy - vortex_cy
    dist_v = np.hypot(dx_v, dy_v) + 1e-6
    vortex_r = 0.165 * work_w
    in_vortex = dist_v < vortex_r

    if USE_PLANETARY_BANDS:
        norm_y = yy / float(work_h)
        desired_sign = np.where((norm_y > 0.36) & (norm_y < 0.64), -1.0, 1.0)
    else:
        desired_sign = np.ones_like(vx)
    del yy, xx

    flip_global = (~in_vortex) & ((vx * desired_sign) < 0)
    vx[flip_global] *= -1.0
    vy[flip_global] *= -1.0

    swirl_x = dy_v if VORTEX_COUNTER_CLOCKWISE else -dy_v
    swirl_y = -dx_v if VORTEX_COUNTER_CLOCKWISE else dx_v
    flip_vortex = in_vortex & ((vx * swirl_x + vy * swirl_y) < 0)
    vx[flip_vortex] *= -1.0
    vy[flip_vortex] *= -1.0

    vortex_falloff = np.exp(-2.0 * ((dist_v / vortex_r) ** 2)) * np.clip((dist_v / vortex_r) * 4.0, 0.0, 1.0)
    vx += (-dx_v / dist_v) * VORTEX_INWARD_PULL * vortex_falloff
    vy += (-dy_v / dist_v) * VORTEX_INWARD_PULL * vortex_falloff
    del dx_v, dy_v, dist_v, swirl_x, swirl_y

    # Tight Coastal Hug
    dist_to_coast = cv2.distanceTransform((elev_hi < 0).astype(np.uint8), cv2.DIST_L2, 5)
    open_ocean_w = np.clip((dist_to_coast - 25.0) / 80.0, 0.0, COASTAL_HUG_STRENGTH) * (~in_vortex)
    vx = vx * (1.0 - open_ocean_w) + desired_sign * open_ocean_w
    vy = vy * (1.0 - open_ocean_w)
    del open_ocean_w, desired_sign, in_vortex

    vx = gaussian_filter(np.hstack([vx, vx, vx]), sigma=3.0)[:, work_w : 2 * work_w]
    vy = gaussian_filter(np.hstack([vy, vy, vy]), sigma=3.0)[:, work_w : 2 * work_w]

    dir_mag = np.hypot(vx, vy) + 1e-6
    vx /= dir_mag
    vy /= dir_mag
    del dir_mag

    # Physical speed modulation
    land_drag = 1.0 - np.clip(np.maximum(elev_hi, 0.0) / 4200.0, 0.0, 0.60)
    strait_boost = np.where((elev_hi < 0) & (dist_to_coast > 2) & (dist_to_coast < 45), 1.25, 1.0)
    vortex_gale = 1.0 + vortex_falloff * 0.65
    del dist_to_coast, vortex_falloff

    speed_field = gaussian_filter(land_drag * strait_boost * vortex_gale, sigma=5.0)
    vx *= speed_field
    vy *= speed_field

    return vx, vy, (vortex_cx / work_w, vortex_cy / work_h)

def main():
    with open(CROP_JSON, "r") as f:
        crop_cfg = json.load(f)

    # Read elevation_5ft.tif directly at WORK_WIDTH using rasterio decimated read (zero RAM spike)
    with rasterio.open(ELEVATION_TIF) as src:
        orig_h, orig_w = src.height, src.width
        work_h = int(round(WORK_WIDTH * (orig_h / orig_w)))
        elev_hi = src.read(
            1,
            out_shape=(work_h, WORK_WIDTH),
            resampling=Resampling.bilinear
        ).astype(np.float32)

    print(f"Tracing wind streamlines at {WORK_WIDTH}x{work_h}...")
    vx, vy, (vcx_norm, vcy_norm) = extract_hand_drawn_wind(WIND_PDF, crop_cfg, elev_hi)

    grid_rows = max(96, int(round(GRID_COLS * (work_h / WORK_WIDTH))))
    vx_grid = cv2.resize(vx, (GRID_COLS, grid_rows), interpolation=cv2.INTER_AREA)
    vy_grid = cv2.resize(vy, (GRID_COLS, grid_rows), interpolation=cv2.INTER_AREA)
    del vx, vy
    gc.collect()

    wind_data = {
        "cols": GRID_COLS,
        "rows": grid_rows,
        "vortex_center_norm": [round(vcx_norm, 4), round(vcy_norm, 4)],
        "vx": np.round(vx_grid, 3).tolist(),
        "vy": np.round(vy_grid, 3).tolist()
    }

    with open(OUTPUT_WIND_JSON, "w") as f:
        json.dump(wind_data, f)
    print(f"Saved {OUTPUT_WIND_JSON} ({GRID_COLS}x{grid_rows} vector grid)!")

    # Render crisp preview
    base_img = cv2.imread("world_rendered_base.png")
    if base_img is None:
        norm = ((elev_hi - elev_hi.min()) / max(1.0, elev_hi.max() - elev_hi.min()) * 200 + 30).astype(np.uint8)
        base_img = np.stack([norm] * 3, axis=-1)

    prev_h = int(round(PREVIEW_WIDTH * (work_h / WORK_WIDTH)))
    preview = cv2.resize(base_img, (PREVIEW_WIDTH, prev_h), interpolation=cv2.INTER_CUBIC)

    step_y = prev_h / grid_rows
    step_x = PREVIEW_WIDTH / GRID_COLS
    for r in range(0, grid_rows, 5):
        for c in range(0, GRID_COLS, 5):
            px = int((c + 0.5) * step_x)
            py = int((r + 0.5) * step_y)
            u, v = float(vx_grid[r, c]), float(vy_grid[r, c])
            end_x = int(px + u * 20)
            end_y = int(py + v * 20)
            cv2.arrowedLine(
                preview, (px, py), (end_x, end_y),
                (255, 255, 255), 1, line_type=cv2.LINE_AA, tipLength=0.32
            )

    cv2.imwrite(OUTPUT_PREVIEW, preview)
    print(f"Saved clean {PREVIEW_WIDTH}x{prev_h} preview: {OUTPUT_PREVIEW}")

if __name__ == "__main__":
    main()
