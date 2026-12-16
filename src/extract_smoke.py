# Required libraries:
# pip install pypdfium2 opencv-python-headless numpy scipy

import os
import json
import pypdfium2 as pdfium
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

# ==========================================
# CONFIGURATION
# ==========================================
SMOKE_PDF = "Smoke .pdf"                  # Update to your smoke PDF filename (e.g. "smoke.pdf" or "Winds.pdf")
CROP_JSON = "master_crop.json"
OUTPUT_VENTS_JSON = "smoke_vents.json"
OUTPUT_SMOKE_SPRITE = "smoke_daub.png"
OUTPUT_MIST_SPRITE = "mist_daub.png"
OUTPUT_CHECK_PNG = "preview_smoke_vents.png"

STROKE_THRESHOLD = 245                   # Captures faint grey/black spiral strokes on white background
MIN_SPIRAL_AREA_PX = 25                  # Filters out tiny 1-2px dust specks

def kuwahara_rgba(img_bgra, radius=4):
    """Applies Disco Elysium faceted oil-paint daubs to transparent RGBA cloud/smoke sprites."""
    bgr = img_bgra[..., :3].astype(np.float32)
    alpha = img_bgra[..., 3:4]
    gray = cv2.cvtColor(img_bgra[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_sq = gray * gray

    pad = radius
    b_pad = np.pad(bgr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    g_pad = np.pad(gray, ((pad, pad), (pad, pad)), mode="reflect")
    gsq_pad = np.pad(gray_sq, ((pad, pad), (pad, pad)), mode="reflect")

    h, w, _ = bgr.shape
    win = radius + 1
    area = float(win * win)

    ii_b = cv2.integral(b_pad)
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
        means.append((box_sum(ii_b, dy, dx) / area).astype(np.float32))
        mg = (box_sum(ii_g, dy, dx) / area).astype(np.float32)
        mgsq = (box_sum(ii_gsq, dy, dx) / area).astype(np.float32)
        vars_.append(np.maximum(0.0, mgsq - mg * mg))

    best_q = np.argmin(np.stack(vars_, axis=0), axis=0)
    means_stack = np.stack(means, axis=0)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out_bgr = np.clip(means_stack[best_q, yy, xx], 0, 255).astype(np.uint8)

    # Also facet the alpha edge slightly so smoke puffs have painterly edges
    a_3 = np.repeat(alpha, 3, axis=-1)
    a_pad = np.pad(a_3.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    ii_a = cv2.integral(a_pad)
    a_means = np.stack([(box_sum(ii_a, dy, dx) / area).astype(np.float32) for dy, dx in [(0, 0), (0, radius), (radius, 0), (radius, radius)]], axis=0)
    out_a = np.clip(a_means[best_q, yy, xx, 0:1], 0, 255).astype(np.uint8)

    return np.concatenate([out_bgr, out_a], axis=-1)

def generate_painterly_sprites():
    """Creates matching oil-painted smoke puff and coastal mist textures for Foundry VTT."""
    rng = np.random.default_rng(515)

    # 1. Painterly Smoke Puff Sprite (128x128 RGBA)
    s_size = 128
    yy, xx = np.meshgrid(np.linspace(-1, 1, s_size), np.linspace(-1, 1, s_size), indexing="ij")
    dist = np.hypot(xx, yy)
    n_smoke = gaussian_filter(rng.standard_normal((s_size, s_size)).astype(np.float32), sigma=6.0)
    n_smoke /= (np.std(n_smoke) + 1e-6)

    radial = np.clip(1.0 - (dist ** 1.6), 0.0, 1.0)
    density = np.clip(radial * (0.78 + n_smoke * 0.22), 0.0, 1.0)

    smoke_bgra = np.zeros((s_size, s_size, 4), dtype=np.uint8)
    # Warm ash-grey & golden-lit smoke shading (BGR)
    shade = np.clip(165 + (xx * -35) + (yy * -25) + n_smoke * 22, 110, 235)
    smoke_bgra[..., 0] = shade * 0.92
    smoke_bgra[..., 1] = shade * 0.96
    smoke_bgra[..., 2] = np.clip(shade * 1.04, 0, 255)
    smoke_bgra[..., 3] = np.clip((density ** 1.2) * 235.0, 0, 235).astype(np.uint8)

    smoke_painted = kuwahara_rgba(smoke_bgra, radius=4)
    cv2.imwrite(OUTPUT_SMOKE_SPRITE, smoke_painted)

    # 2. Painterly Cloud / Mist Bank Sprite (256x256 RGBA)
    m_size = 256
    yy, xx = np.meshgrid(np.linspace(-1, 1, m_size), np.linspace(-1, 1, m_size), indexing="ij")
    dist = np.hypot(xx * 0.85, yy * 1.15)
    n_mist = gaussian_filter(rng.standard_normal((m_size, m_size)).astype(np.float32), sigma=14.0)
    n_mist /= (np.std(n_mist) + 1e-6)

    m_dens = np.clip((1.0 - dist ** 1.8) * (0.72 + n_mist * 0.28), 0.0, 1.0)
    mist_bgra = np.zeros((m_size, m_size, 4), dtype=np.uint8)
    mist_bgra[..., 0] = np.clip(215 + n_mist * 15, 180, 245)
    mist_bgra[..., 1] = np.clip(225 + n_mist * 15, 190, 250)
    mist_bgra[..., 2] = np.clip(238 + n_mist * 15, 200, 255)
    mist_bgra[..., 3] = np.clip((m_dens ** 1.4) * 185.0, 0, 185).astype(np.uint8)

    mist_painted = kuwahara_rgba(mist_bgra, radius=6)
    cv2.imwrite(OUTPUT_MIST_SPRITE, mist_painted)
    print(f"Exported painterly sprites: {OUTPUT_SMOKE_SPRITE} & {OUTPUT_MIST_SPRITE}")

def main():
    generate_painterly_sprites()

    if not os.path.exists(SMOKE_PDF):
        print(f"Note: '{SMOKE_PDF}' not found—skipping PDF vent extraction (update SMOKE_PDF if named differently).")
        return

    with open(CROP_JSON, "r") as f:
        crop_cfg = json.load(f)

    # Render at 4096px wide for fast, accurate spiral detection
    render_w = 4096
    ratio = render_w / float(crop_cfg["target_width"])

    pdf = pdfium.PdfDocument(SMOKE_PDF)
    page = pdf[0]
    width_pts, _ = page.get_size()
    bitmap = page.render(scale=(render_w / width_pts))
    img = np.array(bitmap.to_pil().convert("L"), dtype=np.uint8)
    pdf.close()

    y0, y1 = int(round(crop_cfg["y_min"] * ratio)), int(round(crop_cfg["y_max"] * ratio))
    x0, x1 = int(round(crop_cfg["x_min"] * ratio)), int(round(crop_cfg["x_max"] * ratio))
    cropped = img[y0:y1, x0:x1]
    ch, cw = cropped.shape

    # Group connected spiral strokes into distinct vent clusters
    strokes = (cropped < STROKE_THRESHOLD).astype(np.uint8)
    # Dilate slightly so broken spiral turns merge into one vent cluster
    merged = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(merged)
    vents = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_SPIRAL_AREA_PX:
            continue
        # Bottom-most point of the spiral is usually the vent origin on the ground
        ys_i, xs_i = np.where(labels == i)
        bottom_idx = int(np.argmax(ys_i))
        vx = float(xs_i[bottom_idx]) / float(cw)
        vy = float(ys_i[bottom_idx]) / float(ch)
        vents.append({
            "id": len(vents) + 1,
            "x_norm": round(vx, 4),
            "y_norm": round(vy, 4),
            "scale": round(min(1.8, max(0.7, (area / 1200.0) ** 0.35)), 2)
        })

    with open(OUTPUT_VENTS_JSON, "w") as f:
        json.dump({"vents": vents}, f, indent=2)
    print(f"Detected {len(vents)} smoke spiral vents -> saved {OUTPUT_VENTS_JSON}!")

    # Save visual check overlay on world_rendered_base.png
    preview = cv2.imread("world_rendered_base.png")
    if preview is not None:
        ph, pw = preview.shape[:2]
        for v in vents:
            px, py = int(v["x_norm"] * pw), int(v["y_norm"] * ph)
            cv2.circle(preview, (px, py), 10, (80, 210, 255), 2, lineType=cv2.LINE_AA)
            cv2.putText(preview, f"V{v['id']}", (px + 12, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(OUTPUT_CHECK_PNG, preview)
        print(f"Saved vent verification map: {OUTPUT_CHECK_PNG}")

if __name__ == "__main__":
    main()
