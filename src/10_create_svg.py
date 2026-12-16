import os
import json
import numpy as np
import cv2
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter
from skimage.measure import find_contours, approximate_polygon

VECTORS_JSON = "world_vectors.json"
ELEVATION_TIF = "elevation_5ft.tif"
OUT_SVG = "world_paper_map.svg"

CANVAS_W = 4096
CANVAS_H = 4096  # Matches the square 1:1 normalized XYZ tile coordinate space

def poly_to_svg_path(pts, w, h, close=True):
    if len(pts) < 2:
        return ""
    coords = [f"{pts[0][0] * w:.2f},{pts[0][1] * h:.2f}"]
    for x, y in pts[1:]:
        coords.append(f"L{x * w:.2f},{y * h:.2f}")
    return "M" + " ".join(coords) + (" Z" if close else "")

def main():
    if not os.path.exists(VECTORS_JSON):
        raise FileNotFoundError(f"Run 05_export_vectors.py first to generate '{VECTORS_JSON}'.")

    print(f"Loading {VECTORS_JSON}...")
    with open(VECTORS_JSON, "r") as f:
        vec = json.load(f)

    meta = vec["meta"]
    x_off, y_off = meta["x_off"], meta["y_off"]
    norm_w, norm_h = meta["norm_w"], meta["norm_h"]

    # Generate 2 concentric offshore coastal ripple rings directly from elevation_5ft.tif
    print("Extracting vector offshore coastal ripple curves...")
    ripple_rings = []
    if os.path.exists(ELEVATION_TIF):
        with rasterio.open(ELEVATION_TIF) as src:
            ew = 2048
            eh = int(round(src.height * (ew / src.width)))
            elev = src.read(1, out_shape=(eh, ew), resampling=Resampling.bilinear)

        land_u8 = (elev >= 0).astype(np.uint8)
        dist_sea = gaussian_filter(cv2.distanceTransform(1 - land_u8, cv2.DIST_L2, 5).astype(np.float32), sigma=1.2)
        sx = norm_w / float(ew)
        sy = norm_h / float(eh)

        for ring_px in [6.0, 14.0]:
            ring_paths = []
            for cnt in find_contours(dist_sea, level=ring_px):
                if len(cnt) < 8:
                    continue
                simp = approximate_polygon(cnt, tolerance=1.4)
                if len(simp) >= 4:
                    pts = [[x_off + p[1] * sx, y_off + p[0] * sy] for p in simp]
                    ring_paths.append(poly_to_svg_path(pts, CANVAS_W, CANVAS_H, close=True))
            ripple_rings.append(" ".join(ring_paths))

    print(f"Writing infinite-zoom vector SVG ({OUT_SVG})...")
    map_x = x_off * CANVAS_W
    map_y = y_off * CANVAS_H
    map_w = norm_w * CANVAS_W
    map_h = norm_h * CANVAS_H

    # Combine polygon lists into compound SVG paths for ultra-fast rendering
    coast_d = " ".join(poly_to_svg_path(p, CANVAS_W, CANVAS_H, True) for p in vec["coastlines"])
    river_d = " ".join(poly_to_svg_path(p, CANVAS_W, CANVAS_H, True) for p in vec["rivers"])

    contour_layers = []
    for elev_str, polys in vec.get("elevation_bands", {}).items():
        d_str = " ".join(poly_to_svg_path(p, CANVAS_W, CANVAS_H, True) for p in polys)
        contour_layers.append((elev_str, d_str))

    # Build subtle latitude/longitude graticule lines
    grid_lines = []
    step = map_w / 16.0
    gx = map_x + step
    while gx < map_x + map_w:
        grid_lines.append(f'<line x1="{gx:.1f}" y1="{map_y:.1f}" x2="{gx:.1f}" y2="{map_y + map_h:.1f}" />')
        gx += step
    gy = map_y + step
    while gy < map_y + map_h:
        grid_lines.append(f'<line x1="{map_x:.1f}" y1="{gy:.1f}" x2="{map_x + map_w:.1f}" y2="{gy:.1f}" />')
        gy += step

    svg_parts = [
        f'<svg xmlns="http://w3.org" viewBox="0 0 {CANVAS_W} {CANVAS_H}" width="{CANVAS_W}" height="{CANVAS_H}">',
        '  <defs>',
        '    <filter id="paper-grain" x="0%" y="0%" width="100%" height="100%">',
        '      <feTurbulence type="fractalNoise" baseFrequency="0.04" numOctaves="4" seed="1492" result="noise"/>',
        '      <feColorMatrix type="matrix" values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 0.06 0" in="noise" result="faintNoise"/>',
        '      <feComposite in="faintNoise" in2="SourceGraphic" operator="over"/>',
        '    </filter>',
        '  </defs>',
        '',
        '  <!-- Layer 1: Aged Parchment Sea Background -->',
        '  <g id="parchment-bg">',
        f'    <rect x="{map_x:.2f}" y="{map_y:.2f}" width="{map_w:.2f}" height="{map_h:.2f}" fill="#e6d3b3" filter="url(#paper-grain)"/>',
        '  </g>',
        '',
        '  <!-- Layer 2: Cartographic Graticule Grid -->',
        '  <g id="graticule-grid" stroke="#9e8260" stroke-width="0.9" stroke-opacity="0.32">',
        "    " + "\n    ".join(grid_lines),
        '  </g>',
        '',
        '  <!-- Layer 3: Offshore Coastal Ink Ripples -->',
        '  <g id="coastal-ripples" fill="none" stroke="#6b5239">',
    ]

    if len(ripple_rings) >= 1 and ripple_rings[0]:
        svg_parts.append(f'    <path d="{ripple_rings[0]}" stroke-width="0.85" stroke-opacity="0.34"/>')
    if len(ripple_rings) >= 2 and ripple_rings[1]:
        svg_parts.append(f'    <path d="{ripple_rings[1]}" stroke-width="0.60" stroke-opacity="0.20"/>')

    svg_parts.extend([
        '  </g>',
        '',
        '  <!-- Layer 4: Landmasses & Sepia Ink Shorelines -->',
        '  <g id="landmasses">',
        f'    <path d="{coast_d}" fill="#f0e1c6" fill-rule="evenodd" stroke="#3b2818" stroke-width="1.6" stroke-linejoin="round"/>',
        '  </g>',
        '',
        '  <!-- Layer 5: Topographic Mountain Contours -->',
        '  <g id="mountain-contours" fill="#d9c29c" fill-opacity="0.28" fill-rule="evenodd" stroke="#5c4028" stroke-width="0.7" stroke-opacity="0.48">',
    ])

    for elev_str, d_str in contour_layers:
        if d_str:
            svg_parts.append(f'    <path id="contour-{elev_str}ft" d="{d_str}"/>')

    svg_parts.extend([
        '  </g>',
        '',
        '  <!-- Layer 6: Vector Rivers -->',
        '  <g id="rivers">',
        f'    <path d="{river_d}" fill="#5c4734" fill-opacity="0.78" stroke="none"/>',
        '  </g>',
        '',
        '  <!-- Layer 7: Draw your custom settlements, names, compass & sea monsters here! -->',
        '  <g id="gm-annotations">',
        '  </g>',
        '</svg>'
    ])

    with open(OUT_SVG, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_parts))

    size_mb = os.path.getsize(OUT_SVG) / (1024 * 1024)
    print(f"Done! Saved infinite-zoom {OUT_SVG} ({size_mb:.2f} MB). Open in Illustrator/Affinity/Inkscape to annotate!")

if __name__ == "__main__":
    main()
