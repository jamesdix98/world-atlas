// World Atlas — local building grids (Foundry v14).

const ID = "world-atlas";

const zones = new Map();
const buckets = new Map();

let sceneId = null;
let frame = null;
let mask = null;
let art = null;
let mesh = null;
let timer = null;

const worldReady = () =>
    canvas.ready &&
    canvas.scene?.name === "World" &&
    canvas.scene.grid.type === CONST.GRID_TYPES.SQUARE &&
    canvas.scene.grid.distance === 5;

const activeLevel = () =>
    game.user.viewedLevel ??
    (canvas.scene?.levels?.size === 1
        ? [...canvas.scene.levels.values()][0].id
        : null);

const onLevel = g =>
    !g.levels.length || g.levels.includes(activeLevel());

const intersects = (a,b) =>
    a.l <= b.r &&
    a.r >= b.l &&
    a.t <= b.b &&
    a.b >= b.t;

// =========================================
// LOCAL COORDINATE SYSTEM
// =========================================

function world(g,u,v) {
    const c = Math.cos(g.angle);
    const s = Math.sin(g.angle);

    return {
        x: g.x+c*u-s*v,
        y: g.y+s*u+c*v
    };
}

function local(g,x,y) {
    const c = Math.cos(g.angle);
    const s = Math.sin(g.angle);

    return {
        u: c*(x-g.x)+s*(y-g.y),
        v: -s*(x-g.x)+c*(y-g.y)
    };
}

function corners(g) {
    const s = g.cell;
    const w = g.cols*s;
    const h = g.rows*s;

    return [
        [-s,-s],
        [w+s,-s],
        [w+s,h+s],
        [-s,h+s]
    ].map(([u,v]) => world(g,u,v));
}

function box(points) {
    return {
        l: Math.min(...points.map(p=>p.x)),
        t: Math.min(...points.map(p=>p.y)),
        r: Math.max(...points.map(p=>p.x)),
        b: Math.max(...points.map(p=>p.y))
    };
}

// =========================================
// SPATIAL REGISTRY
// =========================================

function range(b) {
    return [b.l,b.t,b.r,b.b].map(
        n=>Math.floor(n/(128*canvas.grid.size))
    );
}

function remove(id) {
    const g = zones.get(id);

    if (!g) return;

    for (const k of g.keys) {
        const set = buckets.get(k);

        set?.delete(id);

        if (!set?.size) buckets.delete(k);
    }

    zones.delete(id);
}

function put(d) {
    remove(d.id);

    const f = d.getFlag?.(ID,"localGrid");

    if (
        !f ||
        d.hidden ||
        !d.rotation ||
        f.cell !== canvas.grid.size ||
        !Number.isInteger(f.cols) ||
        !Number.isInteger(f.rows) ||
        f.cols < 1 ||
        f.rows < 1 ||
        f.cols > 64 ||
        f.rows > 64
    ) return;

    const w = d.shape?.width;
    const h = d.shape?.height;

    if (w !== f.cols*f.cell || h !== f.rows*f.cell) return;

    const angle = d.rotation*Math.PI/180;

    if (
        Math.abs(Math.sin(angle)) < 1e-8 &&
        Math.cos(angle) > 0
    ) return;

    const g = {
        id: d.id,
        cell: f.cell,
        cols: f.cols,
        rows: f.rows,
        angle,
        x: d.x+w/2,
        y: d.y+h/2,
        levels: Array.from(d.levels ?? []),
        keys: []
    };

    // Native Drawing rotation is around its centre.
    const p = world(g,-w/2,-h/2);

    g.x = p.x;
    g.y = p.y;
    g.bounds = box(corners(g));

    if (![
        g.bounds.l,g.bounds.t,g.bounds.r,g.bounds.b
    ].every(Number.isFinite)) return;

    const [x,y,X,Y] = range(g.bounds);

    for (let i=x; i<=X; i++) {
        for (let j=y; j<=Y; j++) {
            const k = i+","+j;

            if (!buckets.has(k))
                buckets.set(k,new Set());

            buckets.get(k).add(d.id);
            g.keys.push(k);
        }
    }

    zones.set(d.id,g);
}

function rebuild() {
    zones.clear();
    buckets.clear();
    sceneId = null;

    if (!worldReady()) return;

    sceneId = canvas.scene.id;

    for (const d of canvas.scene.drawings.contents)
        put(d);
}

function query(b) {
    if (![b.l,b.t,b.r,b.b].every(Number.isFinite))
        return [];

    const [x,y,X,Y] = range(b);

    let ids = zones.keys();

    if ((X-x+1)*(Y-y+1) <= buckets.size) {
        const keys = new Set();

        for (let i=x; i<=X; i++) {
            for (let j=y; j<=Y; j++) {
                for (const id of buckets.get(i+","+j) ?? [])
                    keys.add(id);
            }
        }

        ids = keys;
    }

    return [...ids]
        .map(id=>zones.get(id))
        .filter(g =>
            onLevel(g) &&
            intersects(g.bounds,b)
        );
}

function zoneAt(x,y) {
    if (
        !worldReady() ||
        sceneId !== canvas.scene.id ||
        ![x,y].every(Number.isFinite)
    ) return null;

    const matches = query({
        l:x,t:y,r:x,b:y
    }).filter(g=>{
        const {u,v} = local(g,x,y);
        const s = g.cell;

        return (
            u >= -s &&
            v >= -s &&
            u < (g.cols+1)*s &&
            v < (g.rows+1)*s
        );
    });

    return matches.length === 1 ? matches[0] : null;
}

// =========================================
// TOKEN SNAPPING
// =========================================

function tokenAllowed(d) {
    const levels = Array.from(d?.levels ?? []);

    return (
        worldReady() &&
        d?.parent?.id === sceneId &&
        (!levels.length || levels.includes(activeLevel()))
    );
}

function snapped(d,data={}) {
    if (
        !tokenAllowed(d) ||
        (data.width ?? d.width) !== 1 ||
        (data.height ?? d.height) !== 1
    ) return null;

    const {width:w,height:h} = d.getSize(data);

    const x = (data.x ?? d.x)+w/2;
    const y = (data.y ?? d.y)+h/2;

    const g = zoneAt(x,y);

    if (!g) return null;

    const {u,v} = local(g,x,y);
    const s = g.cell;

    const p = world(
        g,
        (Math.floor(u/s)+.5)*s,
        (Math.floor(v/s)+.5)*s
    );

    return {
        x: Math.round(p.x-w/2),
        y: Math.round(p.y-h/2)
    };
}

function patchSnap(proto,doc) {
    const original = proto?.getSnappedPosition;

    if (typeof original !== "function") return;

    proto.getSnappedPosition = function(data,...args) {
        const base = original.call(this,data,...args);
        const d = doc(this);

        const p = snapped(d,data ?? {}) ??
            (base
                ? snapped(d,{...data,x:base.x,y:base.y})
                : null);

        return p ? {...base,...p} : base;
    };
}

// =========================================
// LOCAL MOVEMENT MEASUREMENT
// =========================================

function measure(d,waypoints,base) {
    if (
        !tokenAllowed(d) ||
        !Array.isArray(waypoints) ||
        waypoints.length < 2 ||
        base?.segments?.length !== waypoints.length-1 ||
        base?.waypoints?.length !== waypoints.length
    ) return base;

    // Preserve non-standard movement costs.
    if (base.segments.some(s =>
        !Number.isFinite(s.cost) ||
        !Number.isFinite(s.distance) ||
        Math.abs(s.cost-s.distance) > .001
    )) return base;

    const pts = [];

    for (const p of waypoints) {
        if (
            (p.width ?? d.width) !== 1 ||
            (p.height ?? d.height) !== 1 ||
            ![p.x,p.y].every(Number.isFinite) ||
            (p.elevation ?? d.elevation) !==
            (waypoints[0].elevation ?? d.elevation)
        ) return base;

        const {width,height} = d.getSize(p);

        pts.push({
            x:p.x+width/2,
            y:p.y+height/2
        });
    }

    const frames = pts.map(p=>zoneAt(p.x,p.y));

    if (!frames.some(Boolean)) return base;

    const metrics = base.segments.map(s=>({...s}));
    const dist = canvas.grid.distance;

    for (let i=0; i<metrics.length;) {
        const g = frames[i];

        if (g && g === frames[i+1]) {
            let end = i+1;

            while (
                end+1 < pts.length &&
                frames[end+1] === g
            ) end++;

            const m = canvas.grid.measurePath(
                pts.slice(i,end+1).map(p=>{
                    const {u,v} = local(g,p.x,p.y);
                    return {x:u,y:v};
                })
            );

            if (m?.segments?.length !== end-i)
                return base;

            for (let j=i; j<end; j++)
                metrics[j] = m.segments[j-i];

            i = end;

        } else {
            if (frames[i] !== frames[i+1]) {
                const a = pts[i];
                const b = pts[i+1];

                const ft = Math.hypot(
                    b.x-a.x,b.y-a.y
                )*dist/canvas.grid.size;

                const steps = Math.max(
                    1,Math.ceil((ft-.1)/dist)
                );

                metrics[i] = {
                    distance:steps*dist,
                    cost:steps*dist,
                    euclidean:ft,
                    spaces:steps,
                    diagonals:0
                };
            }

            i++;
        }
    }

    const fields = [
        "distance","cost","euclidean",
        "spaces","diagonals"
    ];

    if (metrics.some(m=>fields.some(
        k=>!Number.isFinite(m[k])
    ))) return base;

    const zero = () => Object.fromEntries(
        fields.map(k=>[k,0])
    );

    const total = zero();

    const out = {
        ...base,
        segments:[],
        waypoints:base.waypoints.map(w=>({
            ...w,...zero(),
            forward:null,
            backward:null
        }))
    };

    metrics.forEach((m,i)=>{
        const from = out.waypoints[i];
        const to = out.waypoints[i+1];

        const segment = {
            ...base.segments[i],from,to
        };

        for (const k of fields) {
            segment[k] = m[k];
            total[k] += m[k];
            to[k] = total[k];
        }

        from.forward = segment;
        to.backward = segment;
        out.segments.push(segment);
    });

    return {...out,...total};
}

function patchMeasure(proto,doc) {
    const original = proto?.measureMovementPath;

    if (typeof original !== "function") return;

    proto.measureMovementPath = function(waypoints,...args) {
        return measure(
            doc(this),
            waypoints,
            original.call(this,waypoints,...args)
        );
    };
}

function patchHighlight() {
    const proto = CONFIG.Token.rulerClass?.prototype;
    const original = proto?._getGridHighlightStyle;

    if (typeof original !== "function") return;

    proto._getGridHighlightStyle = function(waypoint,offset) {
        const style = original.call(this,waypoint,offset);

        if (!worldReady()) return style;

        const p = waypoint?.center;
        const q = offset
            ? canvas.grid.getCenterPoint(offset)
            : null;

        if (
            (p && zoneAt(p.x,p.y)) ||
            (q && zoneAt(q.x,q.y))
        ) return {...style,alpha:0};

        return style;
    };
}

// =========================================
// VISUAL GRID MASK
// =========================================

function clearVisual() {
    if (
        mesh &&
        !mesh.destroyed &&
        mesh.mask === mask
    ) mesh.mask = null;

    if (mask && !mask.destroyed) mask.destroy();
    if (art && !art.destroyed) art.destroy();

    mask = art = mesh = null;
}

function render() {
    const atlas = game.worldAtlas;
    const root = atlas?.rootContainer;

    const native = canvas.interface?.grid?.mesh;

    if (
        !worldReady() ||
        !root?.parent ||
        !native?.parent ||
        !native.visible ||
        !native.renderable ||
        native.alpha <= 0
    ) return clearVisual();

    const b = atlas.getExactScreenBounds();
    const s = canvas.grid.size;

    if (
        s*b.scale < 15 ||
        !Number.isFinite(b.scale)
    ) return clearVisual();

    const m = atlas.elevMeta;
    const W = canvas.scene.dimensions.width;

    if (
        b.left < (m?.x_off ?? 0)*W ||
        b.right > ((m?.x_off ?? 0)+(m?.norm_w ?? 1))*W
    ) return clearVisual();

    const rect = {
        l:b.left,t:b.top,
        r:b.right,b:b.bottom
    };

    const visible = query(rect);

    // Do not draw ambiguous overlapping grid areas.
    const show = visible.filter(g=>
        !query(g.bounds).some(h=>
            h !== g && intersects(h.bounds,g.bounds)
        )
    );

    if (!show.length) return clearVisual();

    // Respect masks owned by other systems.
    if (native.mask && native.mask !== mask)
        return clearVisual();

    const parent = native.parent;

    if (
        mesh !== native ||
        !art ||
        art.destroyed ||
        art.parent !== parent
    ) {
        clearVisual();

        mesh = native;

        mask = new PIXI.Graphics();
        art = new PIXI.Graphics();

        mask.eventMode = art.eventMode = "none";

        parent.addChild(mask);

        parent.addChildAt(
            art,
            parent.getChildIndex(native)+1
        );
    }

    // Rebase geometry near the viewport.
    const convert = (x,y) =>
        parent.toLocal(
            root.toGlobal(new PIXI.Point(x,y))
        );

    const origin = convert(b.left,b.top);

    for (const g of [mask,art]) {
        g.position.set(origin.x,origin.y);
        g.clear();
    }

    const pt = p=>{
        const q = convert(p.x,p.y);

        return [
            q.x-origin.x,
            q.y-origin.y
        ];
    };

    const outer = box([
        {x:rect.l,y:rect.t},
        {x:rect.r,y:rect.b},
        ...show.flatMap(corners)
    ]);

    const L = outer.l-s;
    const T = outer.t-s;
    const R = outer.r+s;
    const B = outer.b+s;

    mask.beginFill(0xffffff);

    mask.drawPolygon([
        {x:L,y:T},
        {x:R,y:T},
        {x:R,y:B},
        {x:L,y:B}
    ].flatMap(pt));

    for (const g of show) {
        mask.beginHole();
        mask.drawPolygon(corners(g).flatMap(pt));
        mask.endHole();
    }

    mask.endFill();

    mesh.mask = mask;

    const color = Number(canvas.scene.grid.color);

    art.lineStyle(
        Math.max(.5,1/b.scale),
        Number.isFinite(color) ? color : 0x262820,
        native.alpha
    );

    for (const g of show) {
        const c = g.cell;
        const w = g.cols*c;
        const h = g.rows*c;

        const line = (a,b,C,D)=>
            art.moveTo(...pt(world(g,a,b)))
               .lineTo(...pt(world(g,C,D)));

        for (let i=-1;i<=g.cols+1;i++)
            line(i*c,-c,i*c,h+c);

        for (let j=-1;j<=g.rows+1;j++)
            line(-c,j*c,w+c,j*c);
    }
}

// =========================================
// LIFECYCLE
// =========================================

function schedule() {
    if (frame !== null) return;

    frame = requestAnimationFrame(()=>{
        frame = null;

        try {
            render();
        } catch (e) {
            clearVisual();
            console.warn("Atlas local grid visual",e);
        }
    });
}

function start() {
    rebuild();
    schedule();
    clearInterval(timer);

    if (!worldReady()) return;

    let last = activeLevel();

    timer = setInterval(()=>{
        if (last !== activeLevel()) {
            last = activeLevel();
            schedule();
        }
    },250);
}

Hooks.once("ready",()=>{
    for (const [proto,doc] of [
        [CONFIG.Token.documentClass?.prototype,x=>x],
        [CONFIG.Token.objectClass?.prototype,x=>x.document]
    ]) {
        patchSnap(proto,doc);
        patchMeasure(proto,doc);
    }

    patchHighlight();

    if (canvas.ready) start();
});

Hooks.on("canvasReady",start);
Hooks.on("worldAtlasMounted",schedule);
Hooks.on("canvasPan",schedule);

for (const action of ["create","update","delete"]) {
    Hooks.on(action+"Drawing",d=>{
        if (
            !worldReady() ||
            d.parent?.id !== sceneId
        ) return;

        if (action === "delete") remove(d.id);
        else put(d);

        schedule();
    });
}

Hooks.on("canvasTearDown",()=>{
    if (frame !== null) cancelAnimationFrame(frame);

    frame = null;

    clearInterval(timer);
    timer = null;

    clearVisual();

    zones.clear();
    buckets.clear();
    sceneId = null;
});

