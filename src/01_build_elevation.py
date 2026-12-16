# Required libraries:
# pip install pypdfium2 opencv-python-headless numpy scipy rasterio pillow

import os
import re
import gc
import glob
import json
import pypdfium2 as pdfium
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import rasterio
from rasterio.transform import from_origin

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_DIR = "elevation_pdfs"       # Folder containing -10000.pdf, 0.pdf, 3500.pdf, etc.
OUTPUT_GEOTIFF = "elevation_5ft.tif"
OUTPUT_PREVIEW = "preview_elevation.png"
OUTPUT_CROP_JSON = "master_crop.json"

TARGET_WIDTH = 12288               # 3x scale factor vs 4096 (9x pixel area)
STEP_FEET = 5                      # Quantise interpolated elevation to 5ft steps
NOISE_STRENGTH = 0.25              # Natural organic contour noise
EDGE_TRIM_PX = 8                   # Trims ragged outer mask edges at poles & sides
SEAM_BLEND_PX = 220                # 220px cylindrical morph for seamless East-West ocean wrap

# Scaled Artefact Filter Settings (tuned for TARGET_WIDTH = 12288)
DARKNESS_THRESHOLD = 140
CLEANUP_KERNEL_SIZE = 3
MIN_ISLAND_AREA = 12               # Scales to 765px at 12288 -> eliminates hairline specks
MAX_CHECK_AREA = 3500              # Scales to 31,500px -> removes straight-edged PDF cuts
EXACT_STRAIGHT_PX = 10              # Scales to 27px -> catches thin straight slivers
SUMMIT_PEAK_HEIGHT_FT = 850.0      # Max extra peak height sculpted onto flat top-layer plateaus

def get_sorted_pdf_files(folder):
    files = glob.glob(os.path.join(folder, "*.pdf"))
    parsed = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0].strip()
        if re.match(r"^-?\d+(\.\d+)?$", stem):
            parsed.append((float(stem), f))
    parsed.sort(key=lambda x: x[0])
    return parsed

def is_digital_artefact(contour, area, scale_f=1.0):
    if area >= (MAX_CHECK_AREA * (scale_f ** 2)):
        return False
    peri = cv2.arcLength(contour, True)
    # Lowered from 1.15 to 0.55 so narrow real islands & crescent atolls are never deleted
    if peri == 0 or (area / peri) < (0.55 * scale_f):
        return True
    approx = cv2.approxPolyDP(contour, 0.4 * scale_f, True)
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        return True
    closed_pts = np.vstack([pts, pts[0]])
    diffs = np.diff(closed_pts, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    return float(np.max(seg_lengths)) >= (EXACT_STRAIGHT_PX * scale_f)

def render_pdf_binary(pdf_path, target_width, filter_artefacts=True):
    pdf = pdfium.PdfDocument(pdf_path)
    page = pdf[0]
    width_pts, _ = page.get_size()
    scale = target_width / width_pts

    bitmap = page.render(scale=scale)
    pil_image = bitmap.to_pil().convert("L")
    img = np.array(pil_image, dtype=np.uint8)
    pdf.close()

    _, binary = cv2.threshold(img, DARKNESS_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

    scale_f = target_width / 4096.0
    k_size = max(3, int(round(CLEANUP_KERNEL_SIZE * scale_f)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    if not filter_artefacts:
        return (binary > 0).astype(np.uint8)

    min_area = 6.0 * (scale_f ** 2)
    max_straight = 22.0 * scale_f  # Catches dead-straight digital PDF cuts like the top-left sliver
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cleaned = np.zeros_like(binary, dtype=np.uint8)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri == 0 or (area / peri) < (0.45 * scale_f):
            continue

        # Reject shapes containing a dead-straight digital edge (real coastlines are never ruler-straight)
        if area < (4500.0 * (scale_f ** 2)):
            approx = cv2.approxPolyDP(cnt, 0.35 * scale_f, True)
            pts = approx.reshape(-1, 2)
            if len(pts) >= 3:
                closed_pts = np.vstack([pts, pts[0]])
                diffs = np.diff(closed_pts, axis=0)
                if float(np.max(np.hypot(diffs[:, 0], diffs[:, 1]))) >= max_straight:
                    continue

        cv2.drawContours(cleaned, [cnt], -1, 1, thickness=cv2.FILLED)

    return cleaned


def generate_cylindrical_noise(shape, seed=42):
    """Generates fractal noise that wraps seamlessly from left edge to right edge."""
    h, w = shape
    rng = np.random.default_rng(seed)
    noise = np.zeros((h, w), dtype=np.float32)

    for sigma, weight in [(64, 0.50), (24, 0.30), (8, 0.15), (3, 0.05)]:
        base = rng.standard_normal((h, w)).astype(np.float32)
        pad_x = sigma * 3
        pad_y = sigma * 3
        padded = np.pad(
            np.pad(base, ((0, 0), (pad_x, pad_x)), mode="wrap"),
            ((pad_y, pad_y), (0, 0)),
            mode="reflect"
        )
        blurred = gaussian_filter(padded, sigma=sigma)
        center = blurred[pad_y : pad_y + h, pad_x : pad_x + w]
        center /= (np.std(center) + 1e-6)
        noise += center * weight

    return noise / (np.max(np.abs(noise)) + 1e-6)

def mask_to_sdf(mask):
    """Converts a binary mask (0/1) to a signed distance field (+ inside, - outside)."""
    if not np.any(mask):
        return np.full(mask.shape, -1000.0, dtype=np.float32)
    if np.all(mask):
        return np.full(mask.shape, 1000.0, dtype=np.float32)
    dist_in = distance_transform_edt(mask > 0).astype(np.float32)
    dist_out = distance_transform_edt(mask == 0).astype(np.float32)
    return dist_in - dist_out

def repair_cylindrical_and_polar_masks(cropped_layers, seam_px=220, polar_band=140):
    """
    1. Projects valid ocean contours at row `polar_band` cleanly to y=0 and y=h-1.
    2. Morphs ocean contours across the East-West seam while keeping edge islands intact.
    """
    h, w = cropped_layers[0][1].shape
    scale_f = w / 3035.0
    s_px = int(round(seam_px * scale_f))
    p_band = int(round(polar_band * scale_f))

    repaired = []
    for elev, mask in cropped_layers:
        m = mask.copy()

        if elev < 0:
            m[:p_band, :] = m[p_band : p_band + 1, :]
            m[h - p_band :, :] = m[h - p_band - 1 : h - p_band, :]

            sdf = mask_to_sdf(m)
            west_profile = sdf[:, s_px : s_px + 1]
            east_profile = sdf[:, w - 1 - s_px : w - s_px]

            t_bridge = np.linspace(0.0, 1.0, s_px * 2, dtype=np.float32)[None, :]
            t_smooth = t_bridge * t_bridge * (3.0 - 2.0 * t_bridge)
            bridge_sdf = east_profile * (1.0 - t_smooth) + west_profile * t_smooth

            m[:, :s_px] = (bridge_sdf[:, s_px:] > 0).astype(np.uint8)
            m[:, w - s_px :] = (bridge_sdf[:, :s_px] > 0).astype(np.uint8)
        else:
            land_seam = max(8, int(round(8 * scale_f)))
            polar_cap = int(round(120 * scale_f))
            sdf = mask_to_sdf(m)
            west_profile = sdf[:, land_seam : land_seam + 1]
            east_profile = sdf[:, w - 1 - land_seam : w - land_seam]

            t_bridge = np.linspace(0.0, 1.0, land_seam * 2, dtype=np.float32)[None, :]
            t_smooth = t_bridge * t_bridge * (3.0 - 2.0 * t_bridge)
            bridge_sdf = east_profile * (1.0 - t_smooth) + west_profile * t_smooth

            m[:polar_cap, :land_seam] = (bridge_sdf[:polar_cap, land_seam:] > 0).astype(np.uint8)
            m[:polar_cap, w - land_seam :] = (bridge_sdf[:polar_cap, :land_seam] > 0).astype(np.uint8)
            m[-polar_cap:, :land_seam] = (bridge_sdf[-polar_cap:, land_seam:] > 0).astype(np.uint8)
            m[-polar_cap:, w - land_seam :] = (bridge_sdf[-polar_cap:, :land_seam] > 0).astype(np.uint8)

        repaired.append((elev, m))
        gc.collect()

    return repaired

def main():
    layers = get_sorted_pdf_files(INPUT_DIR)
    if len(layers) < 2:
        raise RuntimeError(f"Need at least 2 numeric PDFs in '{INPUT_DIR}'.")

    print(f"Found {len(layers)} layers: {layers[0][0]:g}ft to {layers[-1][0]:g}ft")

    # 1. Determine crop box from 0.pdf first to save RAM
    zero_path = next((p for e, p in layers if e == 0), layers[0][1])
    print(f"Determining master crop from {os.path.basename(zero_path)}...")
    anchor = render_pdf_binary(zero_path, TARGET_WIDTH, filter_artefacts=True)
    ys, xs = np.where(anchor > 0)

    trim = int(round(EDGE_TRIM_PX * (TARGET_WIDTH / 4096.0)))
    y_min = int(ys.min()) + trim
    y_max = int(ys.max()) + 1 - trim
    x_min = int(xs.min()) + trim
    x_max = int(xs.max()) + 1 - trim

    crop_h = y_max - y_min
    crop_w = x_max - x_min
    print(f"Clean rectangular crop: x=[{x_min}:{x_max}], y=[{y_min}:{y_max}] -> {crop_w}x{crop_h}px")

    del anchor, ys, xs
    gc.collect()

    with open(OUTPUT_CROP_JSON, "w") as f:
        json.dump({
            "target_width": TARGET_WIDTH,
            "x_min": x_min, "x_max": x_max,
            "y_min": y_min, "y_max": y_max
        }, f, indent=2)

    # 2. Stream-render and crop each PDF one by one
    cropped = []
    for elev, path in layers:
        print(f"Rendering & cropping {elev:g}ft ({os.path.basename(path)})...")
        full_m = render_pdf_binary(path, TARGET_WIDTH, filter_artefacts=(elev >= 0))
        cropped.append((elev, full_m[y_min:y_max, x_min:x_max].copy()))
        del full_m
        gc.collect()

    # Repair cylindrical seam and polar edges
    print("Repairing cylindrical seam & polar edges...")
    cropped = repair_cylindrical_and_polar_masks(cropped, seam_px=SEAM_BLEND_PX, polar_band=140)
    gc.collect()

    # Lock all positive layers (elev > 0) strictly inside the clean 0ft coastline mask
    zero_idx = next((idx for idx, (e, _) in enumerate(cropped) if e == 0), None)
    if zero_idx is not None:
        master_land = cropped[zero_idx][1]
        for i in range(zero_idx + 1, len(cropped)):
            e_high, m_high = cropped[i]
            cropped[i] = (e_high, np.minimum(m_high, master_land))

    # Ensure deepest ocean fills frame & enforce nested hierarchy
    cropped[0] = (cropped[0][0], np.ones((crop_h, crop_w), dtype=np.uint8))
    for i in range(len(cropped) - 2, -1, -1):
        elev_low, mask_low = cropped[i]
        _, mask_high = cropped[i + 1]
        cropped[i] = (elev_low, np.maximum(mask_low, mask_high))

    # 3. Low-RAM Cylindrical Distance-Transform Interpolation
    print("Generating cylindrical fractal noise field...")
    fractal_noise = generate_cylindrical_noise((crop_h, crop_w))
    elevation_grid = np.full((crop_h, crop_w), cropped[0][0], dtype=np.float32)

    scale_f = crop_w / 3035.0
    PAD_Y = int(round(250 * scale_f))
    PAD_X = int(round(400 * scale_f))

    for i in range(len(cropped) - 1):
        z0, mask0 = cropped[i]
        z1, mask1 = cropped[i + 1]
        print(f"Interpolating {z0:g}ft -> {z1:g}ft...")

        band = (mask0 > 0) & (mask1 == 0)
        if not np.any(band):
            elevation_grid[mask1 > 0] = z1
            continue

        m0_pad = np.pad(np.pad(mask0 > 0, ((0, 0), (PAD_X, PAD_X)), mode="wrap"), ((PAD_Y, PAD_Y), (0, 0)), mode="edge")
        m1_pad = np.pad(np.pad(mask1 == 0, ((0, 0), (PAD_X, PAD_X)), mode="wrap"), ((PAD_Y, PAD_Y), (0, 0)), mode="edge")

        dist_from_lower = distance_transform_edt(m0_pad)[PAD_Y:-PAD_Y, PAD_X:-PAD_X].astype(np.float32)
        del m0_pad
        dist_to_upper = distance_transform_edt(m1_pad)[PAD_Y:-PAD_Y, PAD_X:-PAD_X].astype(np.float32)
        del m1_pad

        t = np.zeros((crop_h, crop_w), dtype=np.float32)
        denom = dist_from_lower[band] + dist_to_upper[band]
        t[band] = dist_from_lower[band] / np.maximum(denom, 1e-6)
        del dist_from_lower, dist_to_upper

        edge_taper = 4.0 * t * (1.0 - t)
        t_noisy = np.clip(t + fractal_noise * NOISE_STRENGTH * edge_taper, 0.0, 1.0)
        del t, edge_taper

        elevation_grid[band] = z0 + t_noisy[band] * (z1 - z0)
        elevation_grid[mask1 > 0] = z1
        del band, t_noisy
        gc.collect()

    del fractal_noise, cropped
    gc.collect()

        # Sculpt natural jagged peaks onto ALL flat clipped mountain tops (above 1,500ft where slope == 0)
    gy_top, gx_top = np.gradient(elevation_grid)
    flat_highland = (elevation_grid >= 1500.0) & (np.hypot(gx_top, gy_top) < 0.01)
    del gy_top, gx_top

    if np.any(flat_highland) and SUMMIT_PEAK_HEIGHT_FT > 0:
        print(f"Sculpting natural alpine summits onto {int(np.sum(flat_highland)):,} flat plateau pixels...")
        dist_inward = distance_transform_edt(flat_highland.astype(np.uint8)).astype(np.float32)
        # Smooth ramp from 0ft at plateau edge up to full summit height 28px inside
        norm_dist = np.tanh(dist_inward / (28.0 * scale_f))
        del dist_inward

        rng = np.random.default_rng(909)
        ridge_field = np.zeros((crop_h, crop_w), dtype=np.float32)
        for sig, w_oct in [(22.0 * scale_f, 0.50), (8.5 * scale_f, 0.32), (3.0 * scale_f, 0.18)]:
            n = gaussian_filter(rng.standard_normal((crop_h, crop_w)).astype(np.float32), sigma=sig, mode="wrap")
            n /= (np.std(n) + 1e-6)
            ridge_val = np.maximum(0.0, 1.0 - np.abs(n)) ** 1.6
            ridge_field += ridge_val * w_oct
            del n, ridge_val

        ridge_field = np.clip(ridge_field, 0.20, 1.30)
        extra_summit = norm_dist * ridge_field * SUMMIT_PEAK_HEIGHT_FT
        elevation_grid[flat_highland] += extra_summit[flat_highland]
        del norm_dist, ridge_field, extra_summit
        gc.collect()
    del flat_highland

    # 4. Inpaint polar ocean hole & lift pinched seam pocket
    min_z, max_z = float(elevation_grid.min()), float(elevation_grid.max())
    norm_u8 = ((elevation_grid - min_z) / max(1.0, max_z - min_z) * 255.0).astype(np.uint8)

    p_rows = int(round(220 * scale_f))
    k_dil = max(15, int(round(45 * scale_f)) | 1)
    inpaint_mask = np.zeros(elevation_grid.shape, dtype=np.uint8)
    inpaint_mask[:p_rows, :] = (elevation_grid[:p_rows, :] < -5200.0).astype(np.uint8) * 255
    inpaint_mask[-p_rows:, :] = (elevation_grid[-p_rows:, :] < -5200.0).astype(np.uint8) * 255
    inpaint_mask = cv2.dilate(inpaint_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)))

    if np.any(inpaint_mask > 0):
        pad_inp = int(round(250 * scale_f))
        tiled_u8 = np.pad(norm_u8, ((0, 0), (pad_inp, pad_inp)), mode="wrap")
        tiled_mask = np.pad(inpaint_mask, ((0, 0), (pad_inp, pad_inp)), mode="wrap")
        inpainted = cv2.inpaint(tiled_u8, tiled_mask, inpaintRadius=int(round(50 * scale_f)), flags=cv2.INPAINT_TELEA)
        repaired_u8 = inpainted[:, pad_inp:-pad_inp].astype(np.float32)

        blend = gaussian_filter((inpaint_mask > 0).astype(np.float32), sigma=20 * scale_f)
        repaired_elev = min_z + (repaired_u8 / 255.0) * (max_z - min_z)
        elevation_grid = elevation_grid * (1.0 - blend) + repaired_elev * blend

    seam_w = int(round(260 * scale_f))
    seam_zone = np.zeros_like(elevation_grid, dtype=np.float32)
    seam_zone[:, :seam_w] = 1.0
    seam_zone[:, -seam_w:] = 1.0
    seam_weight = gaussian_filter(seam_zone, sigma=25 * scale_f)
    elevation_grid = elevation_grid * (1.0 - seam_weight) + np.maximum(elevation_grid, -6500.0) * seam_weight

    elevation_5ft = (np.round(elevation_grid / STEP_FEET) * STEP_FEET).astype(np.int16)
    del elevation_grid
    gc.collect()

    # 5. Save 16-bit Signed GeoTIFF
    print(f"Writing {OUTPUT_GEOTIFF}...")
    transform = from_origin(0, crop_h, 1, 1)
    with rasterio.open(
        OUTPUT_GEOTIFF,
        "w",
        driver="GTiff",
        height=crop_h,
        width=crop_w,
        count=1,
        dtype="int16",
        crs="EPSG:3857",
        transform=transform,
        compress="lzw"
    ) as dst:
        dst.write(elevation_5ft, 1)

    # 6. Render 4096px preview
    print(f"Rendering {OUTPUT_PREVIEW}...")
    prev_w = min(4096, crop_w)
    prev_h = int(round(crop_h * (prev_w / crop_w)))
    elev_small = cv2.resize(elevation_5ft, (prev_w, prev_h), interpolation=cv2.INTER_AREA).astype(np.float32)

    norm = (elev_small - elev_small.min()) / max(1.0, float(elev_small.max() - elev_small.min()))
    dy, dx = np.gradient(elev_small)
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * 0.15)
    aspect = np.arctan2(-dx, dy)
    shade = np.sin(np.pi / 4) * np.sin(slope) + np.cos(np.pi / 4) * np.cos(slope) * np.cos((315 * np.pi / 180) - aspect)
    shade = np.clip((shade + 1.0) * 0.5, 0.35, 1.15)
    preview = np.clip(norm * 255.0 * shade, 0, 255).astype(np.uint8)
    cv2.imwrite(OUTPUT_PREVIEW, preview)
    print("Done! Check preview_elevation.png.")

if __name__ == "__main__":
    main()

