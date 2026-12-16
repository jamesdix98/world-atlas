import json
import cv2
import numpy as np

# 1. Load your high-res wind vector grid
with open("wind_field.json", "r") as f:
    wind = json.load(f)

vx = np.array(wind["vx"], dtype=np.float32)
vy = np.array(wind["vy"], dtype=np.float32)
speed = np.hypot(vx, vy)

# 2. Load base map for coastline context
base = cv2.imread("world_rendered_base.png", cv2.IMREAD_COLOR)
if base is None:
    h, w = 2892, 4096
    base = np.full((h, w, 3), 40, dtype=np.uint8)
else:
    h, w = base.shape[:2]

# Upscale wind speed smoothly to full map dimensions
speed_full = cv2.resize(speed, (w, h), interpolation=cv2.INTER_CUBIC)

# Normalize wind speed (0.0 = calm mountain shelter -> 1.0 = vortex/strait gale)
s_min, s_max = float(np.percentile(speed_full, 2)), float(np.percentile(speed_full, 99.5))
norm_speed = np.clip((speed_full - s_min) / max(1e-5, s_max - s_min), 0.0, 1.0)
heat_u8 = (norm_speed * 255.0).astype(np.uint8)

# 3. Apply Turbo / Inferno thermal colormap (Blue = Calm -> Green/Yellow = Brisk -> Red = Gale/Vortex)
heatmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)

# Blend 62% thermal heatmap over 38% darkened terrain so islands & mountains stay readable
terrain_gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
terrain_rgb = np.stack([terrain_gray] * 3, axis=-1).astype(np.float32) * 0.65
blended = np.clip(terrain_rgb * 0.38 + heatmap_bgr.astype(np.float32) * 0.62, 0, 255).astype(np.uint8)

# 4. Overlay subtle white flow arrows so direction + speed read together
rows, cols = vx.shape
step_y, step_x = h / rows, w / cols
for r in range(0, rows, 8):
    for c in range(0, cols, 8):
        px = int((c + 0.5) * step_x)
        py = int((r + 0.5) * step_y)
        u, v = float(vx[r, c]), float(vy[r, c])
        cv2.arrowedLine(
            blended, (px, py), (int(px + u * 24), int(py + v * 24)),
            (255, 255, 255), 1, line_type=cv2.LINE_AA, tipLength=0.3
        )

# 5. Add a clean colour legend bar in the bottom-left corner
bar_w, bar_h = 360, 22
x0, y0 = 45, h - 65
grad = np.linspace(0, 255, bar_w, dtype=np.uint8)[None, :]
bar_img = cv2.applyColorMap(np.repeat(grad, bar_h, axis=0), cv2.COLORMAP_TURBO)
cv2.rectangle(blended, (x0 - 4, y0 - 28), (x0 + bar_w + 4, y0 + bar_h + 6), (15, 15, 20), -1)
blended[y0 : y0 + bar_h, x0 : x0 + bar_w] = bar_img
cv2.putText(blended, "CALM (VALLEYS)", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
cv2.putText(blended, "GALE / VORTEX", (x0 + bar_w - 125, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)

cv2.imwrite("wind_heatmap.png", blended)
print("Saved wind_heatmap.png!")
