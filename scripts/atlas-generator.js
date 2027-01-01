import { atlasBuilder } from "./atlas-builder.js";

const ID = "world-atlas";

// Deterministic generation seed.
function hash(text) {
    let n = 2166136261;

    for (const c of text) {
        n = Math.imul(
            n ^ c.charCodeAt(0),
            16777619
        );
    }

    return n >>> 0;
}

// =========================================
// PROCEDURAL HOUSE PLAN
// =========================================

function plan(seed) {
    const cols = 8 + seed % 3;
    const rows = 6 + ((seed >>> 4) % 3);

    const splitX = Math.floor(cols / 2);
    const splitY = Math.floor(rows / 2);

    const edges = [];

    function edge(x, y, X, Y, openings = []) {
        const length = Math.hypot(X-x, Y-y);

        const point = t => [
            x+(X-x)*t/length,
            y+(Y-y)*t/length
        ];

        let last = 0;

        for (const [start,end,kind] of openings) {
            if (start > last) {
                edges.push([
                    ...point(last),
                    ...point(start),
                    "wall"
                ]);
            }

            edges.push([
                ...point(start),
                ...point(end),
                kind
            ]);

            last = end;
        }

        if (last < length) {
            edges.push([
                ...point(last),
                ...point(length),
                "wall"
            ]);
        }
    }

    // Exterior walls, windows and entrance.

    edge(0,0,cols,0,[
        [1,2,"window"],
        [splitX+1,splitX+2,"window"]
    ]);

    edge(0,rows,cols,rows,[
        [splitX,splitX+1,"door"]
    ]);

    edge(0,0,0,rows,[
        [splitY+1,splitY+2,"window"]
    ]);

    edge(cols,0,cols,rows,[
        [splitY+1,splitY+2,"window"]
    ]);

    // Internal partition and bedroom doors.

    edge(0,splitY,cols,splitY,[
        [1,2,"door"],
        [splitX+1,splitX+2,"door"]
    ]);

    edge(splitX,0,splitX,splitY);

    return {cols,rows,edges};
}

// =========================================
// GENERATE NATIVE FOUNDRY DOCUMENTS
// =========================================

async function generateHouse() {
    if (
        !game.user?.isGM ||
        canvas.scene?.name !== "World" ||
        atlasBuilder.busy
    ) return;

    const c = atlasBuilder.context();

    if (!c?.tactical || c.seam) {
        ui.notifications.warn(
            "Zoom to tactical scale, away from the world seam."
        );
        return;
    }

    const scene = c.scene;
    const s = c.s;

    if (
        scene.grid.type !== CONST.GRID_TYPES.SQUARE ||
        scene.grid.distance !== 5
    ) {
        ui.notifications.warn(
            "Generator needs a square 5ft grid."
        );
        return;
    }

    const level = atlasBuilder.currentLevel(scene);

    if (scene.levels?.size && !level) {
        ui.notifications.warn(
            "Select a native scene level first."
        );
        return;
    }

    const center = {
        x: (c.b.left+c.b.right)/2,
        y: (c.b.top+c.b.bottom)/2
    };

    const snap = p => canvas.grid.getSnappedPoint(p,{
        mode: CONST.GRID_SNAPPING_MODES.VERTEX
    });

    const anchor = snap(center);

    const seed = hash(
        scene.id+":"+anchor.x+":"+anchor.y
    );

    const p = plan(seed);

    const w = p.cols*s;
    const h = p.rows*s;

    const {x,y} = snap({
        x:anchor.x-w/2,
        y:anchor.y-h/2
    });

    const angleDeg = seed % 2 ? 30 : 330;
    const angle = angleDeg * Math.PI / 180;

    const cs = Math.cos(angle);
    const sn = Math.sin(angle);

    const project = (u,v) => ({
        x: x+w/2+(u-w/2)*cs-(v-h/2)*sn,
        y: y+h/2+(u-w/2)*sn+(v-h/2)*cs
    });

    const corners = [[0,0],[w,0],[w,h],[0,h]]
        .map(([u,v])=>project(u,v));

    // Reserve a one-square perimeter.

    const bounds = {
        l: Math.min(...corners.map(p=>p.x))-3*s,
        t: Math.min(...corners.map(p=>p.y))-3*s,
        r: Math.max(...corners.map(p=>p.x))+3*s,
        b: Math.max(...corners.map(p=>p.y))+3*s
    };

    if (
        bounds.l < c.map.l ||
        bounds.t < c.map.t ||
        bounds.r > c.map.r ||
        bounds.b > c.map.b ||
        bounds.l < c.b.left ||
        bounds.r > c.b.right ||
        bounds.t < c.b.top ||
        bounds.b > c.b.bottom
    ) {
        ui.notifications.warn(
            "Zoom out slightly or move inland; the full plot must fit."
        );
        return;
    }

    // Basic terrain validation.

    for (const u of [0,.5,1]) {
        for (const v of [0,.5,1]) {
            const sample = project(u*w,v*h);

    const height = game.worldAtlas?.getElevationAt(
        sample.x,sample.y,true
    );

            if (!Number.isFinite(height) || height <= 0) {
                ui.notifications.warn(
                    "Choose a dry land location for the house."
                );
                return;
            }
        }
    }

    // Use our new spatial index to avoid
    // overlapping existing construction.

    const index = game.worldAtlasIndex;

    if (!index) {
        ui.notifications.warn(
            "World Atlas Explorer index is not ready."
        );
        return;
    }

    const occupied = index.query(bounds).rows.some(r =>
        ["Wall","Drawing","Tile","Token"].includes(r.type) &&
        (
            !level ||
            !r.levels?.length ||
            r.levels.includes(level.id)
        )
    );

    if (occupied) {
        ui.notifications.warn(
            "The plot overlaps an existing object. Choose an empty plot."
        );
        return;
    }

    if (!window.confirm(
        "Generate a "+(p.cols*5)+" × "+(p.rows*5)+
        " ft wooden house here, with three rooms?"
    )) return;

    const group = foundry.utils.randomID();
    const material = "wood";

    const levelData = level
        ? {levels:[level.id]}
        : {};

    const flags = kind => ({
        [ID]: {
            builder: {
                group,
                kind,
                material
            }
        }
    });

    // Generate walls, doors and windows.

    const after = p.edges.map(([a,b,A,B,kind]) => ({
        type: "Wall",

        data: {
            _id: foundry.utils.randomID(),

            c: [project(a*s,b*s),project(A*s,B*s)]
        .flatMap(p=>[p.x,p.y]).map(Math.round),

            move: CONST.WALL_MOVEMENT_TYPES.NORMAL,

            sight: kind === "window"
                ? CONST.WALL_SENSE_TYPES.NONE
                : CONST.WALL_SENSE_TYPES.NORMAL,

            light: kind === "window"
                ? CONST.WALL_SENSE_TYPES.NONE
                : CONST.WALL_SENSE_TYPES.NORMAL,

            sound: CONST.WALL_SENSE_TYPES.NORMAL,

            door: kind === "door"
                ? CONST.WALL_DOOR_TYPES.DOOR
                : CONST.WALL_DOOR_TYPES.NONE,

            ds: CONST.WALL_DOOR_STATES.CLOSED,
            dir: CONST.WALL_DIRECTIONS.BOTH,

            ...levelData,
            flags: flags(kind)
        }
    }));

    // Create the floor on the current native level.

    const bottom = level?.elevation?.bottom;
    const top = level?.elevation?.top;

    const elevation = Number.isFinite(bottom)
        ? bottom
        : Number.isFinite(top)
            ? Math.min(0,top-5)
            : 0;

    const floorFlags = flags("floor");

    floorFlags[ID].generator = {
        seed,
        type: "house",
        version: 1
    };

    // Store the local coordinate system,
    // ready for our rotatable grid integration.

    floorFlags[ID].localGrid = {
        ...project(0,0),
        angle,
        cell:s,
        cols:p.cols,
        rows:p.rows
    };

    after.push({
        type: "Drawing",

        data: {
            _id: foundry.utils.randomID(),
            author: game.user.id,
            name: "Generated house",

            x,
            y,
            elevation,
            rotation: angleDeg,

            ...levelData,

            shape: {
                type: "r",
                width: w,
                height: h
            },

            fillType: 0,
            fillAlpha: 0,
            strokeAlpha: 0,
            strokeWidth: 1,
            hidden: false,

            flags: floorFlags
        }
    });

    // Reuse Builder saving, rendering and Undo.

    await atlasBuilder.applyEdit(
        scene,
        [],
        after
    );
}

// =========================================
// TOOLBAR
// =========================================

Hooks.on("getSceneControlButtons", controls => {
    const tools = controls.tokens?.tools;

    if (!tools) return;

    tools.atlasGenerateHouse = {
        name: "atlasGenerateHouse",
        title: "World Atlas — Generate test house",
        icon: "fa-solid fa-house",

        order: Math.max(
            0,
            ...Object.values(tools)
                .map(t => Number(t.order)||0)
        )+1,

        visible: !!game.user?.isGM,
        button: true,

        onChange: () => void generateHouse().catch(error => {
            console.error("Atlas Generator",error);

            ui.notifications.error(
                "House generation failed: "+error.message
            );
        })
    };
});
