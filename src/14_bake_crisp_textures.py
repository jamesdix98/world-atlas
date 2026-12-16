import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

def kuwahara_seamless(img_bgr, radius=3):
    pad = radius
    b_pad = np.pad(img_bgr.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    gray = 0.114 * b_pad[..., 0] + 0.587 * b_pad[..., 1] + 0.299 * b_pad[..., 2]
    gsq = gray * gray

    h, w, _ = img_bgr.shape
    win = radius + 1
    area = float(win * win)

    def box_mean(arr):
        c1 = np.cumsum(arr, axis=0, dtype=np.float32)
        c1 = np.concatenate([np.zeros_like(c1[:1]), c1], axis=0)
        s1 = c1[win:] - c1[:-win]
        c2 = np.cumsum(s1, axis=1, dtype=np.float32)
        c2 = np.concatenate([np.zeros_like(c2[:, :1]), c2], axis=1)
        return (c2[:, win:] - c2[:, :-win]) / area

    mb = box_mean(b_pad)
    mg = box_mean(gray)
    mgsq = box_mean(gsq)
    var = np.maximum(0.0, mgsq - mg * mg)

    offsets = [(0, 0), (0, radius), (radius, 0), (radius, radius)]
    vars_ = np.stack([var[dy:dy+h, dx:dx+w] for dy, dx in offsets], axis=0)
    best_q = np.argmin(vars_, axis=0)
    means_ = np.stack([mb[dy:dy+h, dx:dx+w] for dy, dx in offsets], axis=0)

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return np.clip(means_[best_q, yy, xx], 0, 255).astype(np.uint8)

def make_crisp_biome(filename, base_bgr, accent_bgr, seed):
    size = 512
    rng = np.random.default_rng(seed)
    n1 = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=6.5, mode="wrap")
    n2 = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=2.2, mode="wrap")
    mix = np.clip(0.5 + (n1 / np.std(n1)) * 0.26 + (n2 / np.std(n2)) * 0.20, 0.0, 1.0)[..., None]

    canvas = np.array(base_bgr, dtype=np.float32) * (1.0 - mix) + np.array(accent_bgr, dtype=np.float32) * mix
    ridge = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=3.0, mode="wrap")
    dy, dx = np.gradient(ridge)
    light = np.clip((-dx + dy) * 22.0, -22.0, 28.0)[..., None]
    canvas = np.clip(canvas + light, 0, 255).astype(np.uint8)

    painted = kuwahara_seamless(canvas, radius=3)
    blur = cv2.GaussianBlur(painted, (0, 0), 1.0)
    crisp = cv2.addWeighted(painted, 1.55, blur, -0.55, 0)
    cv2.imwrite(filename, crisp)
    print(f"Saved crisp 5ft biome texture: {filename}")

def make_micro_grain():
    size = 512
    rng = np.random.default_rng(909)
    # Fine grass blades, pebbles & soil flecks (white=255 neutral for PIXI MULTIPLY blend!)
    fine = rng.standard_normal((size, size)).astype(np.float32)
    med = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=1.1, mode="wrap")
    streak = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=(2.2, 0.7), mode="wrap")

    combined = (fine * 0.45 + (med / np.std(med)) * 0.35 + (streak / np.std(streak)) * 0.40)
    # Map to [185..255] so MULTIPLY adds crisp grass/rock texture without darkening the map
    grain_u8 = np.clip(236.0 + combined * 18.0, 175, 255).astype(np.uint8)
    cv2.imwrite("micro_grain_5ft.png", grain_u8)
    print("Saved MULTIPLY-ready micro_grain_5ft.png!")

make_crisp_biome("tex_croft.png", [48, 102, 118], [72, 142, 168], seed=101)
make_crisp_biome("tex_forest.png", [42, 72, 48], [62, 102, 68], seed=202)
make_crisp_biome("tex_crimson.png", [46, 42, 82], [68, 56, 112], seed=303)
make_crisp_biome("tex_sea.png", [92, 56, 26], [134, 98, 44], seed=404)
make_micro_grain()
