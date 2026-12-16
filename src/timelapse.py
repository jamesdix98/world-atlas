# Required libraries:
# pip install pypdfium2 opencv-python-headless numpy scipy rasterio

import os
import json
import math
import pypdfium2 as pdfium
import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter, map_coordinates

# ==========================================
# CONFIGURATION
# ==========================================
CLEAN_BASE_PNG = "world_clean_base.png"
ELEVATION_TIF = "elevation_5ft.tif"
WIND_JSON = "wind_field.json"
SMOKE_PDF = "Smoke .pdf"
CROP_JSON = "master_crop.json"
OUTPUT_VIDEO = "world_timelapse_poc.mp4"

VIDEO_WIDTH = 1600
FPS = 24
TOTAL_FRAMES = 288                       # 12-second smooth, unhurried 24-hour cycle

def generate_noise(shape, sigmas_weights, seed=42):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, dtype=np.float32)
    for sigma, w in sigmas_weights:
        n = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma=sigma, mode="reflect")
        n /= (np.std(n) + 1e-6)
        out += n * w
    return out

def kuwahara_filter(img_bgr, radius=3):
    img = img_bgr.astype(np.float32)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_sq = gray * gray

    pad = radius
    img_pad = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    g_pad = np.pad(gray, ((pad, pad), (pad, pad)), mode="reflect")
    gsq_pad = np.pad(gray_sq, ((pad, pad), (pad, pad)), mode="reflect")

    h, w, _ = img.shape
    win = radius + 1
    area = float(win * win)

    ii_img = cv2.integral(img_pad)
    ii_g = cv2.integral(g_pad)
    ii_gsq = cv2.integral(gsq_pad)

    def box_sum(ii, y0, x0):
        return (
            ii[y0 + win : y0 + win + h, x0 + win : x0 + win + w]
            - ii[y0 : y0 + h, x0 + win : x0 + win + w]
            - ii[y0 + win : y0 + win + h, x0 : x0 + w]
            + ii[y0 : y0 + h, x0 : x0 + w]
        )

    means, vars_ = [], []
    for dy, dx in [(0, 0), (0, radius), (radius, 0), (radius, radius)]:
        means.append((box_sum(ii_img, dy, dx) / area).astype(np.float32))
        mg = (box_sum(ii_g, dy, dx) / area).astype(np.float32)
        mgsq = (box_sum(ii_gsq, dy, dx) / area).astype(np.float32)
        vars_.append(np.maximum(0.0, mgsq - mg * mg))

    best_q = np.argmin(np.stack(vars_, axis=0), axis=0)
    means_stack = np.stack(means, axis=0)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return np.clip(means_stack[best_q, yy, xx], 0, 255).astype(np.uint8)

def build_painterly_coastal_mist(elev, scale_f):
    h, w = elev.shape
    land_u8 = (elev >= 0).astype(np.uint8)
    dist_offshore = cv2.distanceTransform(1 - land_u8, cv2.DIST_L2, 5)
    dist_inland = cv2.distanceTransform(land_u8, cv2.DIST_L2, 5)

    coast_band = np.exp(-((dist_offshore / (46.0 * scale_f)) ** 2)) * np.exp(-((dist_inland / (18.0 * scale_f)) ** 2))
    fog_noise = generate_noise((h, w), [(45 * scale_f, 0.55), (18 * scale_f, 0.30), (6 * scale_f, 0.15)], seed=303)
    fog_patches = np.clip((fog_noise + 0.32) * 1.15, 0.0, 1.0)

    alpha_u8 = np.clip(coast_band * fog_patches * 255.0 * 0.42, 0, 210).astype(np.uint8)
    painted = kuwahara_filter(np.stack([alpha_u8] * 3, axis=-1), radius=max(2, int(round(3 * scale_f))))
    return np.clip(painted[..., 0].astype(np.float32) / 255.0 * 0.55, 0.0, 0.55)

def find_smoke_pdf():
    for candidate in ["Smoke.pdf", "smoke.pdf", "SMOKE.pdf", "smoke_layers.pdf"]:
        if os.path.exists(candidate):
            return candidate
    for fname in os.listdir("."):
        if "smoke" in fname.lower() and fname.lower().endswith(".pdf"):
            return fname
    return SMOKE_PDF

def extract_painterly_smoke_layer(pdf_path, crop_cfg, target_shape, scale_f):
    """Extracts your PDF smoke swirls with fine brushstrokes (radius=2) and wispy edges."""
    h, w = target_shape
    if not os.path.exists(pdf_path):
        print(f"Warning: {pdf_path} not found—skipping PDF smoke layer.")
        return np.zeros((h, w), dtype=np.float32)

    render_w = 2560
    ratio = render_w / float(crop_cfg["target_width"])

    pdf = pdfium.PdfDocument(pdf_path)
    page = pdf[0]
    width_pts, _ = page.get_size()
    bitmap = page.render(scale=(render_w / width_pts))
    img = np.array(bitmap.to_pil().convert("L"), dtype=np.uint8)
    pdf.close()

    y0 = int(round(crop_cfg["y_min"] * ratio))
    y1 = int(round(crop_cfg["y_max"] * ratio))
    x0 = int(round(crop_cfg["x_min"] * ratio))
    x1 = int(round(crop_cfg["x_max"] * ratio))
    cropped = cv2.resize(img[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)

    raw_smoke = np.clip((252.0 - cropped) / 48.0, 0.0, 1.0)
    mask_u8 = (raw_smoke > 0.04).astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
    for i in range(1, num_l):
        if stats[i, cv2.CC_STAT_AREA] < 35:
            raw_smoke[labels == i] = 0.0

    # Add wispy internal texture so flat grey circles break into delicate smoke curls
    wisp_noise = generate_noise((h, w), [(14 * scale_f, 0.6), (5 * scale_f, 0.4)], seed=616)
    textured_smoke = np.clip(raw_smoke * (0.78 + wisp_noise * 0.32), 0.0, 1.0)

    # Fine brushstroke pass (radius=2) + light feather so edges stay delicate
    smoke_u8 = np.clip(gaussian_filter(textured_smoke, sigma=1.4 * scale_f) * 235.0, 0, 255).astype(np.uint8)
    painted = kuwahara_filter(np.stack([smoke_u8] * 3, axis=-1), radius=2)
    soft_smoke = gaussian_filter(painted[..., 0].astype(np.float32) / 235.0, sigma=1.1 * scale_f)
    return np.clip(soft_smoke * 0.65, 0.0, 0.65)

def main():
    base_raw = cv2.imread(CLEAN_BASE_PNG)
    if base_raw is None:
        raise FileNotFoundError(f"Run render_clean.py first to create '{CLEAN_BASE_PNG}'.")

    oh, ow = base_raw.shape[:2]
    w = VIDEO_WIDTH
    h = int(round(oh * (w / ow)))
    scale_f = w / 2048.0
    base = cv2.resize(base_raw, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)

    with rasterio.open(ELEVATION_TIF) as src:
        elev = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear).astype(np.float32)

    with open(CROP_JSON, "r") as f:
        crop_cfg = json.load(f)

    with open(WIND_JSON, "r") as f:
        wind = json.load(f)
    vx = cv2.resize(np.array(wind["vx"], dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    vy = cv2.resize(np.array(wind["vy"], dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)

    smoke_path = find_smoke_pdf()
    print(f"Building painterly coastal mist & extracting fine-brushstroke smoke from '{smoke_path}'...")
    mist_alpha_base = build_painterly_coastal_mist(elev, scale_f)
    smoke_alpha_base = extract_painterly_smoke_layer(smoke_path, crop_cfg, (h, w), scale_f)

    # Precompute terrain slope & aspect for directional hillshade during sun sweep
    smooth_elev = gaussian_filter(elev, sigma=2.2 * scale_f)
    dy, dx = np.gradient(smooth_elev)
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy) * (0.09 / scale_f))
    aspect = np.arctan2(-dx, dy)
    land_mask = (elev >= 0).astype(np.float32)

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    norm_x = xx / float(w)
    mist_col = np.array([225.0, 232.0, 242.0], dtype=np.float32)
    smoke_col = np.array([202.0, 206.0, 214.0], dtype=np.float32)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, FPS, (w, h))

    def advect_field(field, shift_scale, phase_val):
        wy = np.clip(yy - vy * shift_scale * phase_val, 0, h - 1)
        wx = np.mod(xx - vx * shift_scale * phase_val, w)
        return map_coordinates(field, [wy, wx], order=1)

    print(f"Rendering {TOTAL_FRAMES}-frame slow left-to-right golden-hour sun sweep ({OUTPUT_VIDEO})...")
    for frame in range(TOTAL_FRAMES):
        progress = frame / float(TOTAL_FRAMES)
        hour = progress * 24.0

        # 1. Seam-Free Left-to-Right Golden-Hour Sun Sweep + Mid-Day Center Solar Flare
        sun_x = progress
        dx_sun = (norm_x - sun_x + 0.5) % 1.0 - 0.5  # -0.5 (West) to +0.5 (East)
        daylight = np.clip(np.cos(dx_sun * math.pi * 1.65), 0.0, 1.0) ** 1.35
        golden_band = np.exp(-((dx_sun / 0.24) ** 2))

        # Smoothly pivot sun azimuth across dx_sun = 0 (eliminates the harsh vertical seam!)
        local_az = math.pi + np.arctan2(dx_sun, 0.14) * 0.95
        local_alt = np.deg2rad(12.0 + daylight * 42.0)
        ridge_shade = np.sin(local_alt) * np.sin(slope) + np.cos(local_alt) * np.cos(slope) * np.cos(local_az - aspect)

        # Intense Mid-Day Solar Flare when the sun passes the center of the world (progress ~ 0.50)
        center_time_pulse = math.exp(-(((progress - 0.50) / 0.055) ** 2))
        dist_from_center = np.hypot((norm_x - 0.50) * 1.3, (yy / float(h)) - 0.46)
        flare_glow = center_time_pulse * np.exp(-((dist_from_center / 0.34) ** 2))

        brightness = (0.36 + daylight * 0.82 + flare_glow * 0.55) * (1.0 + ridge_shade * 0.32 * land_mask * daylight)
        lit = base * brightness[..., None]

        # Golden-Hour Amber Sunbeam + Radiant Mid-Day Sun Flare + Twilight Indigo Night
        gw = golden_band[..., None]
        nw = (1.0 - daylight)[..., None]
        fw = flare_glow[..., None]

        lit[..., 0] = lit[..., 0] * (1.0 - gw[..., 0] * 0.22) + nw[..., 0] * 18.0 + fw[..., 0] * 45.0
        lit[..., 1] = lit[..., 1] * (1.0 + gw[..., 0] * 0.08) + nw[..., 0] * 4.0  + fw[..., 0] * 78.0
        lit[..., 2] = lit[..., 2] * (1.0 + gw[..., 0] * 0.28) - nw[..., 0] * 8.0  + fw[..., 0] * 105.0

        # 2. Gentle, Slow Wind Drift on Coastal Mist & Fine-Brushstroke PDF Smoke
        phase_a = (progress * 1.5) % 1.0
        phase_b = (progress * 1.5 + 0.5) % 1.0
        w_a = math.sin(phase_a * math.pi)
        w_b = math.sin(phase_b * math.pi)

        mist_a = advect_field(mist_alpha_base, 14.0 * scale_f, phase_a)
        mist_b = advect_field(mist_alpha_base, 14.0 * scale_f, phase_b)
        mist_now = (mist_a * w_a + mist_b * w_b) * (0.88 + 0.12 * math.sin(progress * math.pi * 4))

        smoke_a = advect_field(smoke_alpha_base, 36.0 * scale_f, phase_a)
        smoke_b = advect_field(smoke_alpha_base, 36.0 * scale_f, phase_b)
        smoke_now = (smoke_a * w_a + smoke_b * w_b) * 0.88

        # Tint mist & smoke dynamically with the local daylight wave
        atmos_light = (0.62 + daylight * 0.42)[..., None]
        ma = mist_now[..., None]
        sa = smoke_now[..., None]

        comp = lit * (1.0 - ma) + (mist_col[None, None, :] * atmos_light) * ma
        comp = comp * (1.0 - sa) + (smoke_col[None, None, :] * atmos_light) * sa

        frame_img = np.clip(comp, 0, 255).astype(np.uint8)

        hh, mm = int(hour), int((hour % 1.0) * 60)
        cv2.putText(frame_img, f"SOLAR CYCLE: {hh:02d}:{mm:02d}", (w - 270, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 245), 2, cv2.LINE_AA)
        writer.write(frame_img)

    writer.release()
    print(f"Saved {OUTPUT_VIDEO}! Download and play it to check the left-to-right golden-hour sweep & smoke drift.")

if __name__ == "__main__":
    main()

