import json
import os
import cv2
import numpy as np
import rasterio

from scipy.ndimage import map_coordinates
from skimage.measure import find_contours, approximate_polygon

ELEVATION = "elevation_5ft.tif"
CACHE = "river_acc_fast_v1.npz"

INPUT = "world_vectors.json"
OUTPUT = "world_vectors_refined.json"

THRESHOLD = 80
MAX_FLOW = 40000

MIN_RADIUS = 0.16
MAX_RADIUS = 0.80

MEANDER = 0.85


def build_field(land, values):

    h, w = land.shape

    r = np.full(
        values.shape, -2.0,
        dtype=np.float32
    )

    active = values >= THRESHOLD

    t = np.clip(
        np.log(values[active] / THRESHOLD)
        / np.log(MAX_FLOW / THRESHOLD),
        0.0, 1.0
    )

    r[active] = (
        MIN_RADIUS
        + (MAX_RADIUS - MIN_RADIUS) * t
    )

    radius = np.full(
        (h, w), -2.0,
        dtype=np.float32
    )

    radius[land] = r

    field = np.full(
        (h + 2, w + 2),
        -2.0,
        dtype=np.float32
    )

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):

            region = field[
                1 + dy:1 + dy + h,
                1 + dx:1 + dx + w
            ]

            np.maximum(
                region,
                radius - np.float32(
                    np.hypot(dx, dy)
                ),
                out=region
            )

    return field


def polygons(field, level, inland):

    h, w = inland.shape
    dim = float(max(h, w))

    xoff = (1 - w / dim) * 0.5
    yoff = (1 - h / dim) * 0.5

    result = []

    contours = find_contours(
        field,
        level,
        fully_connected="high"
    )

    for cnt in contours:

        if len(cnt) < 5:
            continue

        y, x = (cnt - 1.0).T

        fade = map_coordinates(
            inland,
            [y, x],
            order=1,
            mode="nearest"
        )

        edge = np.minimum(
            np.minimum(y, h - 1 - y),
            np.minimum(x, w - 1 - x)
        )

        fade *= np.clip(
            edge / 4, 0, 1
        )

        wx = MEANDER * fade * (
            0.65 * np.sin(
                y / 8 + 0.4 * np.sin(x / 11)
            )
            + 0.35 * np.sin((x + y) / 4.2)
        )

        wy = MEANDER * fade * (
            0.65 * np.sin(
                x / 9 + 0.3 * np.sin(y / 13)
            )
            + 0.35 * np.sin((x - y) / 5)
        )

        xy = approximate_polygon(
            np.column_stack((x + wx, y + wy)),
            tolerance=0.08
        )

        if len(xy) < 4:
            continue

        result.append([
            [
                round(xoff + float(px) / dim, 6),
                round(yoff + float(py) / dim, 6)
            ]
            for px, py in xy
        ])

    return result


def main():

    with rasterio.open(ELEVATION) as src:
        land = src.read(1) >= 0

    h, w = land.shape

    stat = os.stat(ELEVATION)

    signature = np.array([
        h,
        w,
        stat.st_size,
        stat.st_mtime_ns
    ], dtype=np.int64)

    with np.load(
        CACHE, allow_pickle=False
    ) as cached:

        if not np.array_equal(
            cached["signature"], signature
        ):
            raise ValueError(
                "Drainage cache does not match elevation."
            )

        values = cached["values"]

    if len(values) != np.count_nonzero(land):
        raise ValueError(
            "Drainage cache does not match land mask."
        )

    print(
        "Building progressive river widths...",
        flush=True
    )

    field = build_field(land, values)

    del values

    inland = cv2.distanceTransform(
        land.astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    inland -= 1.0
    inland /= 4.0

    np.clip(
        inland, 0, 1, out=inland
    )

    with open(INPUT, "r") as f:
        data = json.load(f)

    print(
        "Extracting river surfaces...",
        flush=True
    )

    data["rivers"] = polygons(
        field, 0.0, inland
    )

    # Remove additional styling near river mouths.
    field[1:-1, 1:-1] -= (1.0 - inland)

    for key, level in [
        ("river_banks", -0.08),
        ("river_shallows", 0.03),
        ("river_channels", 0.24)
    ]:

        print(
            "Extracting " + key + "...",
            flush=True
        )

        data[key] = polygons(
            field,
            level,
            inland
        )

    with open(OUTPUT + ".tmp", "w") as f:
        json.dump(
            data,
            f,
            separators=(",", ":")
        )

    os.replace(OUTPUT + ".tmp", OUTPUT)

    print("Saved " + OUTPUT, flush=True)


if __name__ == "__main__":
    main()