import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

size = 512
rng = np.random.default_rng(808)

# Crisp multi-scale ground pebbles, grass blades & rock grain
n1 = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=3.5, mode="wrap")
n2 = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma=1.2, mode="wrap")
n3 = rng.standard_normal((size, size)).astype(np.float32) * 0.65

grain = (n1 / np.std(n1)) * 28.0 + (n2 / np.std(n2)) * 22.0 + n3 * 16.0
base = np.clip(128.0 + grain, 30, 225).astype(np.uint8)

bgr = np.zeros((size, size, 3), dtype=np.uint8)
bgr[..., 0] = np.clip(base.astype(np.float32) - (n1 / np.std(n1)) * 12.0, 0, 255).astype(np.uint8)
bgr[..., 1] = base
bgr[..., 2] = np.clip(base.astype(np.float32) + (n1 / np.std(n1)) * 14.0, 0, 255).astype(np.uint8)

# Sharpen edges so 5ft ground strokes read as crisp paint daubs instead of blur
blur = cv2.GaussianBlur(bgr, (0, 0), 1.5)
sharp = cv2.addWeighted(bgr, 1.65, blur, -0.65, 0)

cv2.imwrite("detail_grain.png", sharp)
print("Saved crisp 512x512 oil-paint detail_grain.png!")
