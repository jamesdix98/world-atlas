// World Atlas Explorer — Foundry v14
const TYPES = {
    Token: "tokens",
    Wall: "walls",
    Drawing: "drawings",
    Tile: "tiles",
    Note: "notes",
    AmbientLight: "lights",
    Region: "regions"
};

const isWorld = () =>
    game.user?.isGM &&
    canvas.ready &&
    canvas.scene?.name === "World";

const overlaps = (a, b) =>
    a.l <= b.r &&
    a.r >= b.l &&
    a.t <= b.b &&
    a.b >= b.t;

// =========================================
// SPATIAL INDEX
// =========================================

class AtlasIndex {
    constructor(size) {
        this.size = size;
        this.records = new Map();
        this.cells = new Map();
        this.members = new Map();
        this.large = new Set();
    }

    range(b) {
        return [b.l, b.t, b.r, b.b]
            .map(n => Math.floor(n / this.size));
    }

    remove(key) {
        for (const c of this.members.get(key) ?? []) {
            const set = this.cells.get(c);
            set.delete(key);

            if (!set.size) this.cells.delete(c);
        }

        this.large.delete(key);
        this.members.delete(key);
        this.records.delete(key);
    }

    set(r) {
        this.remove(r.key);
        this.records.set(r.key, r);

        const [x, y, X, Y] = this.range(r);

        if ((X-x+1) * (Y-y+1) > 256) {
            this.large.add(r.key);
            return;
        }

        const cells = [];

        for (let i = x; i <= X; i++) {
            for (let j = y; j <= Y; j++) {
                const c = i + "," + j;

                if (!this.cells.has(c))
                    this.cells.set(c, new Set());

                this.cells.get(c).add(r.key);
                cells.push(c);
            }
        }

        this.members.set(r.key, cells);
    }

    query(b) {
        if (
            ![b.l, b.t, b.r, b.b].every(Number.isFinite) ||
            b.r < b.l || b.b < b.t
        ) {
            return { rows: [], examined: 0 };
        }

        const [x, y, X, Y] = this.range(b);

        let keys = this.records.keys();

        // Avoid enumerating millions of empty
        // geographical chunks at world scale.

        if ((X-x+1) * (Y-y+1) <= this.cells.size) {
            const candidates = new Set(this.large);

            for (let i = x; i <= X; i++) {
                for (let j = y; j <= Y; j++) {
                    for (const key of
                        this.cells.get(i+","+j) ?? []) {
                        candidates.add(key);
                    }
                }
            }

            keys = candidates;
        }

        const rows = [];
        let examined = 0;

        for (const key of keys) {
            examined++;
            const r = this.records.get(key);

            if (overlaps(r, b)) rows.push(r);
        }

        return { rows, examined };
    }
}

let index = null;
let sceneId = null;
let panel = null;
let rows = [];
let near = new Set();

// =========================================
// DOCUMENT REGISTRY
// =========================================

function record(type, d) {
    let x = d.x;
    let y = d.y;
    let w = 0;
    let h = 0;

    if (type === "Wall") {
        const [a,b,c,e] = d.c ?? [];

        x = Math.min(a,c);
        y = Math.min(b,e);
        w = Math.abs(c-a);
        h = Math.abs(e-b);

    } else if (type === "Region") {
        const b = d.bounds;

        x = b?.x;
        y = b?.y;
        w = b?.width;
        h = b?.height;

    } else if (type === "Token") {
        const s = d.getSize?.() ?? {
            width: d.width * canvas.grid.size,
            height: d.height * canvas.grid.size
        };

        w = s.width;
        h = s.height;

    } else if (type === "Drawing") {
        w = d.shape?.width ?? 0;
        h = d.shape?.height ?? 0;

    } else if (type === "Tile") {
        w = d.width;
        h = d.height;
    }

    if (![x,y,w,h].every(Number.isFinite))
        return null;

    // Conservative bounds for rotated buildings,
    // drawings, tiles and token artwork.

    if (
        !["Wall","Region"].includes(type) &&
        d.rotation && (w || h)
    ) {
        const cx = x + w/2;
        const cy = y + h/2;
        const rad = Math.hypot(w,h)/2;

        x = cx-rad;
        y = cy-rad;
        w = h = 2*rad;
    }

    const f = d.getFlag?.("world-atlas", "builder");

    const levels = Array.from(d.levels ?? []).sort();

    const name =
        d.name ||
        d.label ||
        d.entry?.name ||
        d.texture?.src?.split("/").pop() ||
        type+" "+d.id.slice(0,6);

    return {
        key: type+":"+d.id,
        name: String(name),
        type,
        l: x,
        t: y,
        r: x+w,
        b: y+h,
        levels,
        group: f?.group
            ? JSON.stringify([f.group, levels])
            : null,
        material: f?.material,
        floor: f?.kind === "floor"
    };
}

function rebuild() {
    // 128 x 128 tactical grid squares per chunk.
    index = new AtlasIndex(128 * canvas.grid.size);

    sceneId = canvas.scene.id;

    for (const [type, collection] of Object.entries(TYPES)) {
        for (const d of
            canvas.scene[collection]?.contents ?? []) {

            const r = record(type, d);
            if (r) index.set(r);
        }
    }

    game.worldAtlasIndex = index;
}

// =========================================
// VIEWPORT QUERY WITH HORIZONTAL WRAP
// =========================================

function viewport() {
    const atlas = game.worldAtlas;

    if (!atlas?.rootContainer)
        return { rows: [], examined: 0 };

    const b = atlas.getExactScreenBounds();

    const rect = {
        l: b.left,
        t: b.top,
        r: b.right,
        b: b.bottom
    };

    const W = canvas.scene.dimensions.width;
    const m = atlas.elevMeta;

    if (
        !m ||
        Math.abs(m.x_off) >= .001 ||
        Math.abs(m.norm_w-1) >= .001 ||
        !Number.isFinite(W) ||
        W <= 0
    ) {
        return index.query(rect);
    }

    const span = rect.r - rect.l;

    if (span >= W)
        return index.query({...rect, l:0, r:W});

    const l = ((rect.l % W) + W) % W;

    const a = index.query({
        ...rect,
        l,
        r: Math.min(W,l+span)
    });

    if (l+span <= W) return a;

    const c = index.query({
        ...rect,
        l: 0,
        r: l+span-W
    });

    return {
        rows: [
            ...new Map(
                [...a.rows,...c.rows]
                    .map(r => [r.key,r])
            ).values()
        ],
        examined: a.examined+c.examined
    };
}

// =========================================
// GROUP BUILDER ELEMENTS INTO ROOMS
// =========================================

function searchRows() {
    const out = [];
    const groups = new Map();

    for (const r of index.records.values()) {
        if (!r.group) {
            out.push(r);
            continue;
        }

        let g = groups.get(r.group);

        if (!g) {
            g = {
                ...r,
                key: "Group:"+r.group,
                parts: []
            };

            groups.set(r.group,g);
        }

        g.l = Math.min(g.l,r.l);
        g.t = Math.min(g.t,r.t);
        g.r = Math.max(g.r,r.r);
        g.b = Math.max(g.b,r.b);
        g.floor ||= r.floor;
        g.parts.push(r.key);
    }

    for (const g of groups.values()) {
        g.type = g.floor ? "Room" : "Construction";

        g.name =
            (g.material || "")+" "+g.type+" "+
            String(JSON.parse(g.group)[0]).slice(0,6);

        out.push(g);
    }

    return out.sort((a,b) =>
        a.name.localeCompare(b.name));
}

// =========================================
// WORLD EXPLORER UI
// =========================================

function show() {
    if (!panel || !isWorld()) return;

    const q = panel.querySelector("input")
        .value.toLowerCase().trim();

    const local = panel.querySelector("[data-near]").checked;

    const found = rows.filter(r =>
        (
            !local ||
            near.has(r.key) ||
            r.parts?.some(k => near.has(k))
        ) &&
        (r.name+" "+r.type+" "+r.key)
            .toLowerCase().includes(q)
    );

    const list = panel.querySelector("[data-list]");
    list.replaceChildren();

    panel.querySelector("[data-count]").textContent =
        found.length+" results"+
        (found.length>60 ? " (first 60)" : "");

    for (const r of found.slice(0,60)) {
        const btn = document.createElement("button");
        btn.type = "button";

        const levels = r.levels.map(id =>
            canvas.scene.levels?.get(id)?.name ?? id
        );

        btn.textContent =
            r.name+" · "+r.type+
            (levels.length ? " · "+levels.join(", ") : "");

        Object.assign(btn.style,{
            minHeight: "42px",
            textAlign: "left",
            whiteSpace: "normal"
        });

        btn.onclick = () => {
            if (!isWorld()) return;

            canvas.pan({
                x: (r.l+r.r)/2,
                y: (r.t+r.b)/2,
                scale: (r.type==="Note" ? 5 : 40)
                    / canvas.grid.size
            });
        };

        list.appendChild(btn);
    }
}

function refresh() {
    if (!panel || !isWorld()) return;

    if (
        !index ||
        sceneId !== canvas.scene.id ||
        index.size !== 128*canvas.grid.size
    ) rebuild();

    const start = performance.now();
    const v = viewport();
    const ms = performance.now()-start;

    near = new Set(v.rows.map(r => r.key));
    rows = searchRows();

    panel.querySelector("[data-stats]").textContent =
        "Indexed objects: "+index.records.size+
        "\nOccupied chunks: "+index.cells.size+
        "\nViewport matches: "+near.size+
        "\nCandidates checked: "+v.examined+
        "\nQuery: "+ms.toFixed(2)+" ms"+
        "\nFPS: "+
        (canvas.app?.ticker?.FPS?.toFixed(1) ?? "—")+
        " · Culled: "+
        (game.worldAtlas?._atlasCulled?.size ?? 0);

    show();
}

function close() {
    panel?.remove();
    panel = null;
    rows = [];
    near.clear();
}

function open() {
    if (!isWorld()) return;
    if (panel) return close();

    panel = document.createElement("section");

    Object.assign(panel.style,{
        position: "fixed",
        top: "80px",
        right: "70px",
        zIndex: "1002",
        width: "min(340px, calc(100vw - 145px))",
        maxHeight: "72vh",
        overflow: "auto",
        padding: "12px",
        background: "#201d20f5",
        color: "#eddbb9",
        border: "1px solid #927447",
        borderRadius: "8px"
    });

    panel.innerHTML = `
        <strong>World Atlas Explorer</strong>

        <div style="display:flex;gap:5px;margin:8px 0">
            <button data-refresh type="button">Refresh</button>
            <button data-close type="button">Close</button>
        </div>

        <div data-stats
             style="white-space:pre-line;font-size:12px">
        </div>

        <input type="search"
               placeholder="Find an object or room"
               style="width:100%;margin:10px 0;min-height:42px">

        <label>
            <input type="checkbox" data-near>
            Near viewport
        </label>

        <div data-count></div>
        <div data-list style="display:grid;gap:4px"></div>
    `;

    document.body.appendChild(panel);

    panel.querySelector("[data-refresh]").onclick = refresh;
    panel.querySelector("[data-close]").onclick = close;
    panel.querySelector("input[type=search]").oninput = show;
    panel.querySelector("[data-near]").onchange = refresh;

    refresh();
}

// =========================================
// FOUNDRY HOOKS
// =========================================

Hooks.on("canvasReady", () => {
    if (isWorld()) rebuild();
});

Hooks.on("canvasTearDown", () => {
    close();
    index = null;
    sceneId = null;
    delete game.worldAtlasIndex;
});

for (const type of Object.keys(TYPES)) {
    for (const action of ["create","update","delete"]) {
        Hooks.on(action+type, d => {
            if (
                !index ||
                !isWorld() ||
                d.parent?.id !== sceneId
            ) return;

            if (action==="delete") {
                index.remove(type+":"+d.id);
            } else {
                const r = record(type,d);

                if (r) index.set(r);
                else index.remove(type+":"+d.id);
            }
        });
    }
}

Hooks.on("getSceneControlButtons", controls => {
    const tools = controls.tokens?.tools;
    if (!tools) return;

    tools.worldAtlasExplorer = {
        name: "worldAtlasExplorer",
        title: "World Atlas — Explorer",
        icon: "fa-solid fa-magnifying-glass-location",
        order: Math.max(
            0,
            ...Object.values(tools)
                .map(t => Number(t.order)||0)
        )+1,
        visible: !!game.user?.isGM,
        button: true,
        onChange: open
    };
});
