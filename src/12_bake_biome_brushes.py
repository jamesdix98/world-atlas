import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

def kuwahara_seamless(img_bgr, radius=5):
    """Seamless wrap-around Kuwahara filter so 512x512 tiles repeat with zero seams."""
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

def make_biome_tile(filename, base_bgr, accent_bgr, seed):
    size = 512
    rng = np.random.default_rng(seed)
    n1 = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=10.0, mode="wrap")
    n2 = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=3.5, mode="wrap")
    mix = np.clip(0.5 + (n1 / np.std(n1)) * 0.25 + (n2 / np.std(n2)) * 0.18, 0.0, 1.0)[..., None]

    canvas = np.array(base_bgr, dtype=np.float32) * (1.0 - mix) + np.array(accent_bgr, dtype=np.float32) * mix
    # Add directional golden-hour brushstroke highlight
    ridge = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=5.0, mode="wrap")
    dy, dx = np.gradient(ridge)
    light = np.clip((-dx + dy) * 18.0, -18.0, 24.0)[..., None]
    canvas = np.clip(canvas + light, 0, 255).astype(np.uint8)

    painted = kuwahara_seamless(canvas, radius=6)
    cv2.imwrite(filename, painted)
    print(f"Saved seamless painted texture: {filename}")

# Colors in BGR matching your Disco Elysium / Dishonored palette
make_biome_tile("tex_croft.png", [48, 102, 118], [72, 142, 168], seed=101)    # Warm golden-olive croftlands
make_biome_tile("tex_forest.png", [42, 72, 48], [62, 102, 68], seed=202)      # Deep woodland moss & canopy
make_biome_tile("tex_crimson.png", [46, 42, 82], [68, 56, 112], seed=303)     # Bloodstained dark ironstone
make_biome_tile("tex_sea.png", [92, 56, 26], [134, 98, 44], seed=404)         # Deep marine cerulean water
