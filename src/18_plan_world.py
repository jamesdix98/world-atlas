
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    distance_transform_edt,
    uniform_filter
)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

WIDTH_MI = 155.15
WORK_WIDTH = 1024
SEED = 1644

PORTS = 5
TOWNS = 12
VILLAGES = 36
MIN_ISLAND_MI2 = 1.0


def plan(z, hydro, fertility, anchors, width_mi=WIDTH_MI):
    h, w = z.shape
    pitch = width_mi / w

    sea = z <= 0
    land = (~sea) & (hydro != 2) & np.isfinite(z)
    water = hydro > 0

    if not land.any():
        raise ValueError("No dry land in planning raster")

    def distance(mask):
        if not mask.any():
            return np.full(z.shape, np.inf)

        return distance_transform_edt(
            np.tile(~mask, (1, 3)),
            sampling=pitch
        )[:, w:2*w].copy()

    # Smooth land elevations without blending ocean depths
    # into the coastal terrain.

    den = gaussian_filter(
        land.astype(np.float32),
        1,
        mode=("nearest", "wrap")
    )

    zz = gaussian_filter(
        np.where(land, z, 0),
        1,
        mode=("nearest", "wrap")
    ) / np.maximum(den, 1e-6)

    gy = np.gradient(zz, axis=0) / (pitch * 5280)

    gx = (
        np.roll(zz, -1, axis=1)
        - np.roll(zz, 1, axis=1)
    ) / (2 * pitch * 5280)

    grade = np.hypot(gx, gy) * 100

    coast = distance(sea)
    fresh = distance((water & land) | (hydro == 2))

    cover = uniform_filter(
        land.astype(np.float32),
        size=5,
        mode=("nearest", "wrap")
    )

    flat = np.exp(-(grade / 9)**2)
    river = np.exp(-fresh / 0.8)
    coastal = np.exp(-((coast - 0.3) / 0.65)**2)

    rng = np.random.default_rng(SEED)
    noise = rng.random(z.shape) * 0.025

    base = (
        0.49 * flat
        + 0.25 * fertility
        + 0.19 * river
        + 0.07 * cover
        + noise
    )

    port_score = (
        0.53 * coastal
        + 0.32 * flat
        + 0.10 * cover
        + 0.05 * river
        + noise
    )

    valid = land & ~water & (z >= 5) & (grade <= 14)

    # ==========================================
    # BUILD WRAPPING ROAD NETWORK
    # ==========================================

    print("Building road graph...", flush=True)

    node = np.full((h, w), -1, np.int32)
    rr, cc = np.where(land)

    node[rr, cc] = np.arange(len(rr), dtype=np.int32)

    cost = (
        1
        + (grade / 10)**2
        + 1.8 * (hydro == 1)
    )

    aa, bb, ww = [], [], []

    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        r2 = rr + dy
        c2 = (cc + dx) % w

        inside = r2 < h

        r = rr[inside]
        c = cc[inside]
        R = r2[inside]
        C = c2[inside]

        ok = land[R, C]

        # Prevent diagonal roads cutting through water.
        if dy and dx:
            ok &= land[r, C] & land[R, c]

        r, c, R, C = r[ok], c[ok], R[ok], C[ok]

        a = node[r, c]
        b = node[R, C]

        dist = pitch * np.hypot(dy, dx)

        edge_grade = (
            np.abs(z[R, C] - z[r, c])
            / (dist * 5280) * 100
        )

        wt = dist * (
            (cost[r, c] + cost[R, C]) / 2
            + (edge_grade / 12)**2
        )

        aa.extend([a, b])
        bb.extend([b, a])
        ww.extend([wt, wt])

    graph = coo_matrix(
        (
            np.concatenate(ww),
            (np.concatenate(aa), np.concatenate(bb))
        ),
        shape=(len(rr), len(rr))
    ).tocsr()

    _, components = connected_components(
        graph,
        directed=False
    )

    island = np.full((h, w), -1, np.int32)
    island[rr, cc] = components

    area = np.bincount(components) * pitch * pitch

    # ==========================================
    # SETTLEMENT PLACEMENT
    # ==========================================

    sites = []
    blocked = np.zeros((h, w), bool)

    Y, X = np.ogrid[:h, :w]

    def reserve(y, x, radius):
        dx = np.abs(X - x)
        dx = np.minimum(dx, w - dx) * pitch

        blocked[:] |= (
            dx * dx
            + ((Y - y) * pitch)**2
            < radius * radius
        )

    def add(y, x, kind, name, manual=False,
            uv=None, radius=2.2):

        if uv is None:
            uv = [(x + 0.5) / w, (y + 0.5) / h]

        n = int(node[y, x])

        # Platform cities need authored docks and terrain.
        if kind == "platform_city":
            n = -1

        s = dict(
            id=(
                f"manual-{len(sites)+1}"
                if manual
                else f"{kind}-{x}-{y}"
            ),
            name=name,
            kind=kind,
            uv=[round(float(v), 7) for v in uv],
            manual=manual,
            elevation_ft=round(float(z[y, x]), 1),
            grade_pct=(
                round(float(grade[y, x]), 1)
                if n >= 0 else None
            ),
            island=int(components[n]) if n >= 0 else None,
            road_node=n
        )

        sites.append(s)
        reserve(y, x, radius)

        return s

    # Place authored settlements before procedural ones.

    for a in anchors:
        u, v = map(float, a["uv"])

        if not (0 <= u < 1 and 0 <= v <= 1):
            raise ValueError("Anchor outside map: " + a["name"])

        s = add(
            min(h - 1, int(v * h)),
            int(u * w),
            a["kind"],
            a["name"],
            True,
            [u, v],
            float(a.get("reserve_mi", 3))
        )

        if s["road_node"] < 0:
            print(
                "Anchor reserved without land roads:",
                a["name"],
                flush=True
            )

    def pick(kind, score, mask, count, radius):
        for _ in range(count):

            v = np.where(
                mask & ~blocked,
                score,
                -np.inf
            )

            i = int(np.argmax(v))

            if not np.isfinite(v.flat[i]):
                break

            y, x = np.unravel_index(i, z.shape)

            n = 1 + sum(
                s["kind"] == kind for s in sites
            )

            add(
                y, x, kind,
                f'{kind.replace("_", " ").title()} {n:02d}',
                radius=radius
            )

    # Major ports

    pick(
        "port_city",
        port_score,
        valid & (coast <= 0.85)
        & (cover >= 0.40) & (grade <= 8),
        PORTS,
        5.5
    )

    # Inland market towns

    pick(
        "market_town",
        base,
        valid & (cover >= 0.65) & (grade <= 10),
        TOWNS,
        3.6
    )

    # Populate substantial islands that have been overlooked.

    for i in np.argsort(-area):

        if area[i] < MIN_ISLAND_MI2:
            break

        if any(s["island"] == i for s in sites):
            continue

        pick(
            "village",
            base + 0.15 * coastal,
            valid & (island == i),
            1,
            2.0
        )

    remaining = max(
        0,
        VILLAGES - sum(
            s["kind"] == "village" for s in sites
        )
    )

    pick("village", base, valid, remaining, 2.0)

    print(
        f"{len(sites)} settlements; selecting road connections...",
        flush=True
    )

    # ==========================================
    # CONNECT SETTLEMENTS
    # ==========================================

    def direct(a, b):
        u, v = sites[a]["uv"]
        U, V = sites[b]["uv"]

        dx = abs(u - U)
        dx = min(dx, 1 - dx) * width_mi

        return np.hypot(dx, (v - V) * h * pitch)

    links = []

    islands = sorted({
        s["island"]
        for s in sites
        if s["island"] is not None
    })

    for k in islands:

        ids = [
            i for i, s in enumerate(sites)
            if s["island"] == k
        ]

        pairs = sorted(
            (direct(a, b), a, b)
            for ix, a in enumerate(ids)
            for b in ids[ix+1:]
        )

        parent = {i: i for i in ids}

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        extras = []

        for d, a, b in pairs:
            A, B = root(a), root(b)

            if A != B:
                parent[A] = B
                links.append((a, b))

            elif d <= 7:
                extras.append((a, b))

        links.extend(extras[:len(ids)//3])

    # ==========================================
    # TERRAIN-AWARE ROAD ROUTING
    # ==========================================

    roads = []
    sources = sorted({a for a, b in links})

    for i, a in enumerate(sources):

        src = sites[a]["road_node"]

        dist, prev = dijkstra(
            graph,
            indices=src,
            return_predecessors=True
        )

        for A, b in links:

            if A != a:
                continue

            dst = sites[b]["road_node"]

            if not np.isfinite(dist[dst]):
                print("Unreachable:", sites[a]["name"],
                      sites[b]["name"])
                continue

            chain = [dst]

            while chain[-1] != src:
                chain.append(int(prev[chain[-1]]))

                if chain[-1] < 0:
                    raise RuntimeError(
                        "Broken road predecessor chain"
                    )

            chain = np.array(chain[::-1])

            y = rr[chain]
            x = cc[chain]

            dx = np.abs(np.diff(x))
            dx = np.minimum(dx, w - dx)

            length = float(
                np.hypot(dx, np.diff(y)).sum() * pitch
            )

            points = np.column_stack((
                (x + 0.5) / w,
                (y + 0.5) / h
            ))

            roads.append(dict(
                id=f"road-{len(roads)+1}",
                endpoints=[
                    sites[a]["id"],
                    sites[b]["id"]
                ],
                length_mi=round(length, 3),
                points=np.round(points, 7).tolist()
            ))

        print(
            f"Routing {i+1}/{len(sources)}",
            flush=True
        )

    for s in sites:
        s.pop("road_node")

    return sites, roads


def main():

    import rasterio
    from rasterio.enums import Resampling
    import cv2
    import matplotlib.pyplot as plt

    print("Loading terrain...", flush=True)

    with rasterio.open("elevation_5ft.tif") as src:
        w = min(WORK_WIDTH, src.width)
        h = round(src.height * w / src.width)

        z = src.read(
            1,
            out_shape=(h, w),
            resampling=Resampling.bilinear,
            masked=True
        ).astype(np.float32).filled(-10000)

    with rasterio.open("hydro_mask.tif") as src:
        raw_hydro = src.read(1)

    # Preserve narrow rivers during downsampling.
    river_mask = cv2.resize(
        (raw_hydro == 1).astype(np.uint8) * 255,
        (w, h),
        interpolation=cv2.INTER_AREA
    )

    lake_mask = cv2.resize(
        (raw_hydro == 2).astype(np.uint8) * 255,
        (w, h),
        interpolation=cv2.INTER_AREA
    )

    hydro = np.zeros((h, w), dtype=np.uint8)
    hydro[river_mask > 0] = 1
    hydro[lake_mask > 0] = 2

    del raw_hydro, river_mask, lake_mask

    fertility = np.full(z.shape, 0.5, np.float32)

    if Path("biomes.png").exists():

        with rasterio.open("biomes.png") as src:

            if src.count >= 3:
                rgb = src.read(
                    [1, 2, 3],
                    out_shape=(3, h, w),
                    resampling=Resampling.nearest
                ).transpose(1, 2, 0)

            else:
                bgr = cv2.imread(
                    "biomes.png",
                    cv2.IMREAD_COLOR
                )

                if bgr is None:
                    raise ValueError("Cannot decode biomes.png")

                rgb = cv2.resize(
                    bgr, (w, h),
                    interpolation=cv2.INTER_NEAREST
                )[:, :, ::-1]

        hsv = cv2.cvtColor(
            np.ascontiguousarray(rgb, dtype=np.uint8),
            cv2.COLOR_RGB2HSV
        )

        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        fertility[(H >= 22) & (H <= 42) & (S > 40)] = 1
        fertility[(H > 42) & (H <= 88) & (S > 35)] = 0.65
        fertility[((H <= 12) | (H >= 165)) & (S > 45)] = 0.25
        fertility[(S <= 35) & (V > 150)] = 0.15

    features = (
        json.loads(
            Path("world_features.json").read_text()
        )
        if Path("world_features.json").exists()
        else {}
    )

    sites, roads = plan(
        z,
        hydro,
        fertility,
        features.get("settlements", [])
    )

    payload = dict(
        version=1,
        coordinate_space="raster_uv",
        world_width_mi=WIDTH_MI,
        world_height_mi=WIDTH_MI * h / w,
        planning_width=w,
        planning_height=h,
        settlements=sites,
        roads=roads,
        terrain_features=features.get("terrain_features", [])
    )

    Path("world_civilisation_plan.json").write_text(
        json.dumps(payload, indent=2)
    )

    # ==========================================
    # PREVIEW
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(17, 12),
        facecolor="#20282b"
    )

    ax.set_facecolor("#203c4a")

    img = None

    if Path("world_rendered_base.png").exists():

        with rasterio.open("world_rendered_base.png") as src:

            if (
                src.count >= 3
                and abs(src.width/src.height - w/h) < 0.02
            ):
                img = src.read(
                    [1, 2, 3],
                    out_shape=(3, h, w),
                    resampling=Resampling.bilinear
                ).transpose(1, 2, 0)

    if img is None:

        img = np.empty((h, w, 3), np.float32)
        img[:] = [0.13, 0.24, 0.31]

        land = z > 0
        col = np.clip(z[land] / 3500, 0, 1)[:, None]

        img[land] = (
            np.array([0.5, 0.51, 0.31]) * (1-col)
            + np.array([0.67, 0.60, 0.46]) * col
        )

    ax.imshow(img, extent=[0, 1, h/w, 0])

    for r in roads:

        p = np.array(r["points"])

        cuts = np.where(
            np.abs(np.diff(p[:, 0])) > 0.5
        )[0] + 1

        for part in np.split(p, cuts):

            ax.plot(
                part[:, 0],
                part[:, 1] * h/w,
                color="#f4c877",
                linewidth=0.75,
                alpha=0.85
            )

    for s in sites:

        u, v = s["uv"]
        k = s["kind"]
        big = s["manual"] or k == "port_city"

        ax.scatter(
            u, v*h/w,
            s=48 if big else 17 if k == "market_town" else 7,
            marker="D" if s["manual"] else "s" if big else "o",
            color="#f7da91" if big else "#e2b46b",
            edgecolors="#3b3024",
            linewidths=0.6,
            zorder=3
        )

        if big or k == "market_town":
            ax.text(
                u + 0.004,
                v*h/w,
                s["name"],
                fontsize=6,
                color="#fff2cf",
                zorder=4
            )

    ax.set(
        xlim=(0, 1),
        ylim=(h/w, 0),
        aspect="equal"
    )

    ax.axis("off")

    fig.savefig(
        "preview_civilisation.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.05
    )

    plt.close(fig)

    print(
        f"Done: {len(sites)} settlements and {len(roads)} roads."
    )


if __name__ == "__main__":
    main()
